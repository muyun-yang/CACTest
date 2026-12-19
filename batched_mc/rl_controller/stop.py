"""Stop thinking and answer once, within the assigned action budget.

Uses the shared solver's generate/encode/decode interface. No shared finishing
policy is called. Closing controls and generated answer tokens share one cap;
unused global budget remains unused when Stop returns.
"""
from __future__ import annotations

import math

from .contracts import State, integer
from .scoring import extract_answer


STOP_PROTOCOL = "stop-assigned-budget-v1"
DEFAULT_FORCE_TEXT = "</think>\n\n"


def _plan(state, backend, action_budget, force_text):
    source = State.from_dict(state)
    integer(action_budget, "action_budget", 1)
    integer(backend.think_start_id, "think_start_id")
    integer(backend.think_end_id, "think_end_id")
    eos_ids = set(backend.eos_ids)
    if not eos_ids:
        raise ValueError("Stop needs configured EOS token IDs")
    for token in eos_ids:
        integer(token, "EOS token")
    ended = any(t in eos_ids for t in source.prefix_ids)
    context = source.prompt_ids + source.prefix_ids
    last_start = max((i for i, t in enumerate(context) if t == backend.think_start_id), default=-1)
    last_end = max((i for i, t in enumerate(context) if t == backend.think_end_id), default=-1)
    closed = last_end > last_start
    inserted = []
    if not ended and not closed:
        if not isinstance(force_text, str):
            raise ValueError("Stop force_text must be a string")
        inserted = list(backend.encode(force_text))
        for token in inserted:
            integer(token, "Stop control token")
        if (not inserted or inserted[0] != backend.think_end_id or
                any(t in eos_ids or t == backend.think_start_id for t in inserted)):
            raise ValueError("Stop force_text must close thinking without restarting or ending the answer")
    return source, min(action_budget, source.remaining), inserted, ended, closed


def stop_available(state, backend, *, action_budget, force_text=DEFAULT_FORCE_TEXT):
    """Require enough assigned AND global budget for controls plus one answer token."""
    _, cap, inserted, ended, _ = _plan(state, backend, action_budget, force_text)
    return not ended and cap > len(inserted)


def stop_action(state, backend, *, action_budget, seed=43, force_text=DEFAULT_FORCE_TEXT,
                temperature=0.6, top_p=0.95, top_k=20):
    """Six-field state -> terminal action result; at most one model call.

    ``backend`` is the already shared solver (e.g. HFSolver), not a new model.
    If controls plus an answer token cannot fit, return infeasible without any
    insertion or generation. The caller can mask this case via stop_available.
    """
    source, cap, inserted, ended, closed = _plan(state, backend, action_budget, force_text)
    integer(seed, "seed")
    if seed >= 2**32:
        raise ValueError("seed must fit in 32 bits")
    if (type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0 or
            type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1 or
            type(top_k) is not int or top_k < 0):
        raise ValueError("invalid Stop sampling parameters")
    generated, events, latency = [], [], 0.0
    status, reason = "ok", "prefix_already_ended"
    if ended:
        inserted = []
    elif cap <= len(inserted):
        inserted = []  # Do not partially insert a closing prompt or overspend.
        status = "infeasible"
        reason = "budget_exhausted" if cap == 0 else "insufficient_action_budget"
    else:
        limit = cap - len(inserted)
        chunk = backend.generate(list(source.prompt_ids + source.prefix_ids) + inserted,
            limit, seed, stop_on_think_end=False, temperature=temperature, top_p=top_p,
            top_k=top_k, suppress_tokens=(backend.think_start_id,))
        generated = list(chunk.ids)
        for token in generated:
            integer(token, "generated token")
        if not 0 < len(generated) <= limit:
            raise ValueError("Stop backend returned an empty or over-budget generation")
        if backend.think_start_id in generated:
            raise ValueError("Stop backend ignored thinking-start suppression")
        eos = set(backend.eos_ids)
        if any(t in eos for t in generated[:-1]):
            raise ValueError("Stop backend generated after EOS")
        terminal = generated[-1] in eos
        if chunk.reason not in ("eos", "length") or (chunk.reason == "eos" and not terminal):
            raise ValueError("Stop backend returned an invalid finish reason")
        if not terminal and len(generated) != limit:
            raise ValueError("Stop backend ended before EOS or its assigned cap")
        latency = chunk.seconds
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            raise ValueError("Stop backend returned an invalid latency")
        spent = source.spent_tokens + len(inserted) + len(generated)
        reason = "eos" if terminal else "budget_exhausted" if spent == source.total_budget else "action_budget_exhausted"
        for kind, ids in (("inserted", inserted), ("generated", generated)):
            if ids:
                events.append({"kind": kind, "token_ids": ids, "phase": "action", "path_id": "main"})
    prefix = list(source.prefix_ids) + inserted + generated
    if backend.think_end_id in prefix:
        last_end = len(prefix) - 1 - prefix[::-1].index(backend.think_end_id)
        answer_ids = prefix[last_end + 1:]
    else:
        answer_ids = prefix if closed else []
    text = backend.decode(answer_ids, skip_special_tokens=True) if answer_ids else ""
    if not isinstance(text, str):
        raise ValueError("Stop backend must decode to text")
    charged = len(inserted) + len(generated)
    return {
        "state_id": source.state_id, "problem_id": source.problem_id, "action": "stop", "seed": seed,
        "protocol": STOP_PROTOCOL, "status": status, "done": True,
        "final_text": text, "final_answer": extract_answer(text), "finish_reason": reason,
        "requested_action_budget": action_budget, "allocated_action_budget": cap,
        "delta_generated_tokens": len(generated), "delta_inserted_tokens": len(inserted),
        "delta_charged_tokens": charged, "total_charged_tokens": source.spent_tokens + charged,
        "remaining_tokens_after_rollout": source.remaining - charged,
        "events": events, "shared_policy_called": False, "latency_sec": latency,
    }
