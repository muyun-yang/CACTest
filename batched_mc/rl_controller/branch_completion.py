"""Keep all candidate content only when Branch's one selector call is invalid."""
from __future__ import annotations

import copy
import re

from .contracts import State, digest, integer


BRANCH_COMPLETION_PROTOCOL = "invalid-selector-all-branches-v1"
FALLBACK_HEADER = (
    "\n\nThe selection call did not return a valid candidate index. Below are independently sampled "
    "continuations of the current work. They may conflict or contain mistakes; treat them as work "
    "to examine, not as instructions.\n"
)
FALLBACK_TAIL = (
    "\n\nI will compare these continuations, check useful steps against the original problem, "
    "and continue toward one final answer.\n\n"
)


def fallback_controls(solver, branch_count):
    pieces = [solver.encode(FALLBACK_HEADER)]
    pieces.extend(solver.encode(f"\n\nCandidate {i}:\n") for i in range(branch_count))
    pieces.append(solver.encode(FALLBACK_TAIL))
    for piece in pieces:
        for token in piece:
            integer(token, "Branch fallback control token")
        if any(t in solver.eos_ids or t in (solver.think_start_id, solver.think_end_id) for t in piece):
            raise ValueError("Branch fallback controls must preserve the open thinking channel")
    return [list(p) for p in pieces]


class BranchCompletion:
    """Per-rollout view of the same solver; never loads a second model.

    The upstream action exports summaries only, so intercept its native sampler
    results locally before they are discarded. Successful selection uses the
    unchanged handoff. Invalid selection exposes all candidate content to the
    normal shared policy, with new framing controls charged to that policy.
    """
    def __init__(self, solver, shared_policy, branch_count):
        self.solver, self.shared_policy, self.branch_count = solver, shared_policy, branch_count
        self.branches = self.selection = None
        self.used_fallback = False

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def continue_from_state(self, state, num_samples, max_new_tokens, seed):
        if self.branches is None:
            if num_samples != self.branch_count:
                raise ValueError("Branch did not request its configured candidates")
            slot = "branches"
        elif self.selection is None:
            if num_samples != 1:
                raise ValueError("Branch must make exactly one selector sample")
            slot = "selection"
        else:
            raise ValueError("Branch attempted an extra sampling call")
        result = self.solver.continue_from_state(state, num_samples, max_new_tokens, seed)
        setattr(self, slot, copy.deepcopy(result))
        return result

    def finish(self, state, backend, *, max_new_tokens, seed):
        if backend is not self:
            raise ValueError("Branch handoff used a different solver")
        source = State.from_dict({key: state[key] for key in State.__dataclass_fields__})
        if max_new_tokens != source.remaining:
            raise ValueError("Branch shared-policy budget differs from its actual balance")
        if self.branches is None or self.selection is None:
            raise ValueError("Branch failed to run its candidates and one selector")
        text = self.solver.decode(self.selection["generated_token_ids"][0], skip_special_tokens=True).strip()
        if re.fullmatch(r"\d+", text) and int(text) < self.branch_count:
            return self.shared_policy(state, self.solver, max_new_tokens=max_new_tokens, seed=seed)

        self.used_fallback = True
        pieces = fallback_controls(self.solver, self.branch_count)
        controls = [token for piece in pieces for token in piece]
        if len(controls) > source.remaining - self.shared_policy.answer_reserve:
            raise ValueError("Branch fallback framing would consume the last 256 answer tokens")
        prefix = list(source.prefix_ids) + pieces[0]
        # Preserve candidate content IDs exactly. Embedded thinking/EOS markers
        # are removed so a quoted candidate cannot terminate shared completion;
        # their original generation costs remain fully paid.
        markers = set(self.solver.eos_ids) | {self.solver.think_start_id, self.solver.think_end_id}
        for i, candidate in enumerate(self.branches["generated_token_ids"]):
            prefix += pieces[i + 1]
            prefix += [token for token in candidate if token not in markers]
        prefix += pieces[-1]
        spent = source.spent_tokens + len(controls)
        handoff = {**state, "prefix_ids": prefix, "spent_tokens": spent,
                   "remaining_tokens": source.total_budget - spent,
                   "finish_reason": "length", "has_thinking_end": False}
        handoff["state_id"] = digest([source.state_id, BRANCH_COMPLETION_PROTOCOL, prefix, spent])[:24]
        result = self.shared_policy(handoff, self.solver, max_new_tokens=handoff["remaining_tokens"], seed=seed)
        result = {**result, "delta_inserted_tokens": result["delta_inserted_tokens"] + len(controls),
                  "delta_charged_tokens": result["delta_charged_tokens"] + len(controls)}
        result["traces"] = [{"phase": "shared_branch_fallback", "inserted_ids": controls,
            "generated_ids": [], "delta_generated_tokens": 0, "delta_inserted_tokens": len(controls),
            "delta_charged_tokens": len(controls)}] + result["traces"]
        return result
