"""Strict boundaries: six-field state in, budget-audited terminal outcome out."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class State:
    state_id: str
    problem_id: str
    prompt_ids: tuple[int, ...]
    prefix_ids: tuple[int, ...]
    total_budget: int
    spent_tokens: int

    @classmethod
    def from_dict(cls, row):
        if not isinstance(row, dict) or set(row) != set(cls.__dataclass_fields__):
            raise ValueError("state must have exactly the six agreed fields (metadata/gold stored separately)")
        for name in ("state_id", "problem_id"):
            if not isinstance(row[name], str) or not row[name].strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("prompt_ids", "prefix_ids"):
            if not isinstance(row[name], list):
                raise ValueError(f"{name} must be a list of original token IDs")
            for token in row[name]:
                integer(token, name)
        if not row["prompt_ids"]:
            raise ValueError("prompt_ids must not be empty")
        integer(row["total_budget"], "total_budget", 1)
        integer(row["spent_tokens"], "spent_tokens")
        if not len(row["prefix_ids"]) <= row["spent_tokens"] <= row["total_budget"]:
            raise ValueError("need len(prefix_ids) <= spent_tokens <= total_budget")
        return cls(**{**row, "prompt_ids": tuple(row["prompt_ids"]), "prefix_ids": tuple(row["prefix_ids"])})

    def to_dict(self):
        return {**asdict(self), "prompt_ids": list(self.prompt_ids), "prefix_ids": list(self.prefix_ids)}

    @property
    def remaining(self):
        return self.total_budget - self.spent_tokens


def load_states(path):
    states = [State.from_dict(row) for row in read_jsonl(path)]
    if not states or len({s.state_id for s in states}) != len(states):
        raise ValueError(f"{path}: empty states or duplicate state_id")
    return states


def assert_disjoint(**splits):
    names = list(splits)
    for index, name in enumerate(names):
        ids = {s.problem_id for s in splits[name]}
        for other in names[index + 1:]:
            overlap = ids & {s.problem_id for s in splits[other]}
            if overlap:
                raise ValueError(f"problem_id overlap between {name}/{other}: {sorted(overlap)[:5]}")


@dataclass(frozen=True)
class Outcome:
    rollout_id: str
    state_id: str
    action: str
    seed: int
    protocol_id: str
    status: str
    final_text: str
    finish_reason: str
    delta_generated_tokens: int
    delta_inserted_tokens: int
    delta_charged_tokens: int
    total_charged_tokens: int
    # Includes every path, even discarded ones. Control/inserted tokens are paid.
    events: list[dict]
    # Upstream actions may return an extracted answer without reasoning text.
    final_answer: str | None = None

    @classmethod
    def from_dict(cls, row):
        if not isinstance(row, dict) or set(row) != set(cls.__dataclass_fields__):
            raise ValueError("outcome fields must match rl_controller.contracts.Outcome exactly")
        return cls(**row)

    def validate(self, state, action, seed, rollout_id, protocol_id):
        expected = (rollout_id, state.state_id, action, seed, protocol_id)
        if (self.rollout_id, self.state_id, self.action, self.seed, self.protocol_id) != expected:
            raise ValueError("outcome identity/protocol mismatch")
        if self.status not in ("ok", "abstain"):
            raise RuntimeError(f"rollout did not complete: {self.status}; {self.finish_reason}")
        if not isinstance(self.final_text, str) or not isinstance(self.finish_reason, str) or not self.finish_reason:
            raise ValueError("outcome needs final_text and nonempty finish_reason")
        if self.final_answer is not None and (not isinstance(self.final_answer, str) or not self.final_answer.strip()):
            raise ValueError("final_answer must be a nonempty string or null")
        if self.status == "ok" and not (self.final_text.strip() or self.final_answer is not None):
            raise ValueError("empty text/answer must be reported as abstain")
        if self.status == "abstain" and self.final_answer is not None:
            raise ValueError("an extracted answer must not be silently marked abstain")
        for name in ("seed", "delta_generated_tokens", "delta_inserted_tokens", "delta_charged_tokens", "total_charged_tokens"):
            integer(getattr(self, name), name)
        if self.delta_generated_tokens + self.delta_inserted_tokens != self.delta_charged_tokens:
            raise ValueError("generated + inserted != charged increment")
        if self.total_charged_tokens != state.spent_tokens + self.delta_charged_tokens:
            raise ValueError("history cost was lost/refunded or counted twice")
        if self.total_charged_tokens > state.total_budget:
            raise ValueError("rollout exceeded total budget")
        if not isinstance(self.events, list):
            raise ValueError("events must be a list")
        totals = {"generated": 0, "inserted": 0}
        for event in self.events:
            if not isinstance(event, dict) or set(event) not in (
                    {"kind", "token_ids", "phase", "path_id"}, {"kind", "count", "phase", "path_id"}):
                raise ValueError("event needs kind, phase, path_id, and original token_ids OR a declared count")
            if event["kind"] not in totals or event["phase"] not in ("action", "finish"):
                raise ValueError("event kind/phase invalid")
            if not isinstance(event["path_id"], str) or not event["path_id"]:
                raise ValueError("event path_id invalid")
            if "token_ids" in event:
                if not isinstance(event["token_ids"], list):
                    raise ValueError("event token_ids must be a list")
                for token in event["token_ids"]:
                    integer(token, "event token")
                count = len(event["token_ids"])
            else:
                integer(event["count"], "event count")
                count = event["count"]
            totals[event["kind"]] += count
        if (totals["generated"], totals["inserted"]) != (self.delta_generated_tokens, self.delta_inserted_tokens):
            raise ValueError("event ledger does not match reported costs")


@dataclass(frozen=True)
class Grade:
    success: bool
    extracted_answer: str | None
    evaluation_version: str

    def validate(self):
        if type(self.success) is not bool or not isinstance(self.evaluation_version, str) or not self.evaluation_version:
            raise ValueError("invalid grade")
        if self.extracted_answer is not None and not isinstance(self.extracted_answer, str):
            raise ValueError("extracted_answer must be string or null")


def reward_components(grade: Grade, outcome: Outcome, state: State, remaining_budget_weight: float):
    if (type(remaining_budget_weight) not in (int, float) or not math.isfinite(remaining_budget_weight)
            or remaining_budget_weight < 0):
        raise ValueError("remaining_budget_weight must be finite and nonnegative")
    remaining = state.total_budget - outcome.total_charged_tokens
    if not 0 <= remaining <= state.total_budget:
        raise ValueError("invalid terminal remaining budget")
    accuracy = float(grade.success)
    fraction = remaining / state.total_budget
    bonus = remaining_budget_weight * fraction
    return {"accuracy": accuracy, "remaining_tokens": remaining, "remaining_fraction": fraction,
            "remaining_budget_weight": remaining_budget_weight, "remaining_bonus": bonus, "total": accuracy + bonus}


def reward(grade: Grade, outcome: Outcome, state: State, remaining_budget_weight: float):
    return reward_components(grade, outcome, state, remaining_budget_weight)["total"]
