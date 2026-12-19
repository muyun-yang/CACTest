"""Project six-field states, preserve metadata, split by problem, normalize labels."""
from dataclasses import asdict
from pathlib import Path
import random

from .contracts import State, append_jsonl, digest, read_jsonl, write_json


def prepare(states_paths, output, source_split, labels=None, label_key="problem_id", answer_key="answer",
            train_fraction=0.8, validation_fraction=0.1, seed=42):
    if source_split != "train":
        raise ValueError("RL training preparation requires a source train split; do not train on MATH-500 test")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("need positive train/validation/test fractions")
    states, metadata, seen = [], [], set()
    forbidden = {"gold", "gold_answer", "answer", "correct", "reward", "success", "output_ids", "raw_output", "final_answer"}
    for source in states_paths:
        for row in read_jsonl(source):
            if set(row) & forbidden:
                raise ValueError("state source contains gold/future/outcome fields; provide a states file")
            state = State.from_dict({key: row[key] for key in State.__dataclass_fields__})
            if state.state_id in seen:
                raise ValueError("duplicate state_id across source files")
            seen.add(state.state_id)
            states.append(state)
            metadata.append({"state_id": state.state_id, "source": str(source),
                             "metadata": {k: v for k, v in row.items() if k not in State.__dataclass_fields__}})
    problems = sorted({s.problem_id for s in states})
    if len(problems) < 3:
        raise ValueError("need at least 3 distinct problems for train/validation/test")
    random.Random(seed).shuffle(problems)
    n_train = min(len(problems) - 2, max(1, int(len(problems) * train_fraction)))
    n_validation = min(len(problems) - n_train - 1, max(1, int(len(problems) * validation_fraction)))
    membership = {p: "train" if i < n_train else "validation" if i < n_train + n_validation else "test"
                  for i, p in enumerate(problems)}
    normalized = {}
    if labels:
        state_to_problem = {s.state_id: s.problem_id for s in states}
        for source in labels:
            for row in read_jsonl(source):
                uid = row[label_key]
                if label_key == "state_id":
                    if uid not in state_to_problem:
                        continue
                    uid = state_to_problem[uid]
                if uid not in membership:
                    continue
                answer = row[answer_key]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("gold answer must be a nonempty string")
                if uid in normalized and normalized[uid] != answer:
                    raise ValueError(f"conflicting gold for problem_id={uid}")
                normalized[uid] = answer
        missing = set(problems) - set(normalized)
        if missing:
            raise ValueError(f"missing labels for {len(missing)} problems: {sorted(missing)[:5]}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("train", "validation", "test"):
        (output / f"{name}.jsonl").touch(exist_ok=False)
    for state, meta in zip(states, metadata):
        append_jsonl(output / (membership[state.problem_id] + ".jsonl"), state.to_dict())
        append_jsonl(output / "metadata.jsonl", meta)
    for uid in sorted(normalized):
        append_jsonl(output / "labels.jsonl", {"problem_id": uid, "answer": normalized[uid]})
    manifest = {"source_split": source_split, "seed": seed, "train_fraction": train_fraction,
                "validation_fraction": validation_fraction, "source_digest": digest([s.to_dict() for s in states]),
                "sources": [str(p) for p in states_paths],
                "splits": {name: {"problems": sum(v == name for v in membership.values()),
                                   "states": sum(membership[s.problem_id] == name for s in states)}
                           for name in ("train", "validation", "test")}}
    write_json(output / "manifest.json", manifest)
    return manifest
