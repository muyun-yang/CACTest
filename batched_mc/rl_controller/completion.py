"""One frozen-solver completion policy shared by Continue, Restart and Branch."""
from __future__ import annotations

import math

from .contracts import State, integer


COMPLETION_PROTOCOL = "natural-completion-v1"
NATURAL_PROMPT = (
    "\n\nI will continue solving the original problem from the current work, check uncertain steps, "
    "and conclude when the answer is ready. I will finish with one line in the form "
    "Final answer: <answer>.\n\n"
)
FORCE_PROMPT = (
    "\n\nI must now conclude with the best supported answer and give the final answer "
    "in the requested format without further reasoning.\n</think>\n\n"
)


def thinking_closed(backend, prompt, prefix):
    context = list(prompt) + list(prefix)
    start = max((i for i, t in enumerate(context) if t == backend.think_start_id), default=-1)
    end = max((i for i, t in enumerate(context) if t == backend.think_end_id), default=-1)
    return end > start


def answer_text(backend, prompt, prefix):
    """Only the answer channel is eligible for extraction; never a thinking box."""
    if not thinking_closed(backend, prompt, prefix):
        return ""
    if backend.think_end_id in prefix:
        cut = len(prefix) - prefix[::-1].index(backend.think_end_id)
        prefix = prefix[cut:]
    return backend.decode(prefix, skip_special_tokens=True)


class NaturalCompletion:
    def __init__(self, backend, *, answer_reserve, answer_extractor, sampling,
                 natural_prompt=NATURAL_PROMPT, force_prompt=FORCE_PROMPT):
        integer(answer_reserve, "answer_reserve", 1)
        if not isinstance(natural_prompt, str) or not isinstance(force_prompt, str):
            raise ValueError("shared-policy prompts must be strings")
        self.backend, self.answer_reserve = backend, answer_reserve
        self.answer_extractor, self.sampling = answer_extractor, dict(sampling)
        self.natural_prompt, self.force_prompt = natural_prompt, force_prompt
        self.natural_ids = list(backend.encode(natural_prompt))
        self.force_ids = list(backend.encode(force_prompt))
        for ids in (self.natural_ids, self.force_ids):
            for token in ids:
                integer(token, "shared-policy control token")
            if any(t in backend.eos_ids or t == backend.think_start_id for t in ids):
                raise ValueError("shared-policy prompts must not end the response or reopen thinking")
        if backend.think_end_id in self.natural_ids:
            raise ValueError("natural completion prompt must not close thinking")
        if backend.think_end_id not in self.force_ids or len(self.force_ids) >= answer_reserve:
            raise ValueError("answer reserve must pay for the closing prompt and an answer token")

    def describe(self):
        return {"protocol": COMPLETION_PROTOCOL, "answer_reserve": self.answer_reserve,
                "natural_prompt": self.natural_prompt, "force_prompt": self.force_prompt,
                "natural_prompt_tokens": len(self.natural_ids), "force_prompt_tokens": len(self.force_ids),
                "sampling": self.sampling}

    def __call__(self, state, backend, *, seed, max_new_tokens=None, remaining_budget=None,
                 temperature=None, top_p=None, top_k=None):
        if backend is not self.backend:
            raise ValueError("all actions and shared completion must use the same solver instance")
        if set(state) & {"gold", "gold_answer", "answer", "correct", "reward", "output_ids", "raw_output", "final_answer"}:
            raise ValueError("shared policy received gold, future output or an outcome")
        source = State.from_dict({key: state[key] for key in State.__dataclass_fields__})
        limits = [value for value in (max_new_tokens, remaining_budget) if value is not None]
        if len(limits) != 1 or type(limits[0]) is not int or limits[0] != source.remaining:
            raise ValueError("shared policy must receive exactly the actual remaining budget")
        if "remaining_tokens" in state and state["remaining_tokens"] != source.remaining:
            raise ValueError("handoff remaining_tokens is inconsistent")
        integer(seed, "seed")
        if seed >= 2**32:
            raise ValueError("seed must fit in 32 bits")
        for key, value in (("temperature", temperature), ("top_p", top_p), ("top_k", top_k)):
            if value is not None and value != self.sampling[key]:
                raise ValueError("shared-policy sampling must be identical across actions")
        prefix, spent, traces, latency = list(source.prefix_ids), source.spent_tokens, [], 0.0

        def trace(phase, generated=(), inserted=(), reason=None):
            traces.append({"phase": phase, "generated_ids": list(generated), "inserted_ids": list(inserted),
                "delta_generated_tokens": len(generated), "delta_inserted_tokens": len(inserted),
                "delta_charged_tokens": len(generated) + len(inserted), "finish_reason": reason})

        def generate(limit, phase, offset, answer_only=False):
            nonlocal spent, latency
            chunk = backend.generate(list(source.prompt_ids) + prefix, limit, (seed + offset) % 2**32,
                stop_on_think_end=False, **self.sampling,
                suppress_tokens=(backend.think_start_id,) if answer_only else ())
            ids = list(chunk.ids)
            for token in ids:
                integer(token, "generated token")
            if not 0 < len(ids) <= limit or any(t in backend.eos_ids for t in ids[:-1]):
                raise ValueError("shared policy received invalid/over-budget output or output after EOS")
            ended = ids[-1] in backend.eos_ids
            if chunk.reason not in ("eos", "length") or (chunk.reason == "eos" and not ended):
                raise ValueError("shared policy received an invalid generation finish reason")
            if not ended and len(ids) != limit:
                raise ValueError("generation ended before EOS or its requested cap")
            if answer_only and backend.think_start_id in ids:
                raise ValueError("solver ignored answer-only thinking-start suppression")
            if type(chunk.seconds) not in (int, float) or not math.isfinite(chunk.seconds) or chunk.seconds < 0:
                raise ValueError("invalid solver latency")
            prefix.extend(ids)
            spent += len(ids)
            latency += chunk.seconds
            trace(phase, generated=ids, reason="eos" if ended else "length")
            return ended

        ended = any(t in backend.eos_ids for t in prefix)
        reason = "prefix_already_ended" if ended else "budget_exhausted"
        if not ended and not thinking_closed(backend, source.prompt_ids, prefix):
            natural_room = source.total_budget - spent - self.answer_reserve
            if natural_room > 0:
                if natural_room > len(self.natural_ids):
                    prefix.extend(self.natural_ids)
                    spent += len(self.natural_ids)
                    trace("shared_prompt", inserted=self.natural_ids)
                    natural_room -= len(self.natural_ids)
                ended = generate(natural_room, "shared_natural", 0)
        if not ended:
            room = source.total_budget - spent
            if not thinking_closed(backend, source.prompt_ids, prefix):
                if room > len(self.force_ids):
                    prefix.extend(self.force_ids)
                    spent += len(self.force_ids)
                    trace("shared_force_prompt", inserted=self.force_ids)
                else:
                    room = 0
                    reason = "insufficient_finish_budget"
            room = min(room, source.total_budget - spent)
            if room > 0:
                ended = generate(room, "shared_answer", 1, answer_only=True)
        if ended and reason != "prefix_already_ended":
            reason = "eos"
        if spent == source.total_budget and not ended:
            reason = "budget_exhausted"
        text = answer_text(backend, list(source.prompt_ids), prefix)
        answer = self.answer_extractor(text) if text.strip() else None
        if answer is not None and (not isinstance(answer, str) or not answer.strip()):
            raise ValueError("answer extractor must return a nonempty string or None")
        generated = sum(t["delta_generated_tokens"] for t in traces)
        inserted = sum(t["delta_inserted_tokens"] for t in traces)
        if generated + inserted != spent - source.spent_tokens or spent > source.total_budget:
            raise ValueError("shared completion costs are inconsistent")
        return {"state_id": source.state_id, "problem_id": source.problem_id, "status": "ok", "done": True,
                "final_text": text, "final_answer": answer, "finish_reason": reason,
                "delta_generated_tokens": generated, "delta_inserted_tokens": inserted,
                "delta_charged_tokens": generated + inserted, "total_charged_tokens": spent,
                "latency_sec": latency, "traces": traces}
