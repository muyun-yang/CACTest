"""Independent answer extraction/grading; labels never enter policy/action calls."""
from dataclasses import asdict
import importlib.metadata
from pathlib import Path
import re

from .contracts import Grade, digest, read_jsonl


def extract_answer(text):
    # Ignore thinking when a closing marker is present. Never score an arbitrary
    # intermediate expression if the final answer is absent.
    text = text.rsplit("</think>", 1)[-1]
    matches = list(re.finditer(r"(?im)^\s*Final answer\s*:\s*([^\n]+)", text))
    if matches:
        return matches[-1].group(1).strip()
    marker = text.rfind("\\boxed{")
    if marker >= 0:
        start = marker + len("\\boxed{")
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return text[start:index].strip() or None
    return None


class LabelScorer:
    def __init__(self, config):
        self.labels = {}
        for row in read_jsonl(config["labels"]):
            if set(row) != {"problem_id", "answer"} or not isinstance(row["answer"], str) or not row["answer"].strip():
                raise ValueError("labels JSONL needs exactly problem_id and nonempty answer string")
            if not isinstance(row["problem_id"], str) or not row["problem_id"] or row["problem_id"] in self.labels:
                raise ValueError("invalid or duplicate label problem_id")
            self.labels[row["problem_id"]] = row["answer"]
        self.mode = config.get("mode", "math_verify")
        if self.mode not in ("exact_test_only", "math_verify"):
            raise ValueError("unknown scoring mode")
        self.version = "final-marker-or-boxed-v1/" + self.mode
        if self.mode == "math_verify":
            from math_verify import parse, verify
            self.parse, self.verify = parse, verify
            self.version += "/" + importlib.metadata.version("math-verify")
            # Label parsing failures are data errors, not incorrect predictions.
            self.parsed_labels = {key: self._parse_answer(answer) for key, answer in self.labels.items()}
            bad = [key for key, value in self.parsed_labels.items() if not value]
            if bad:
                raise ValueError(f"unparseable gold labels: {bad[:5]}")

    def _parse_answer(self, answer):
        value = answer if "$" in answer or "\\(" in answer or "\\[" in answer else "$" + answer + "$"
        return self.parse(value, fallback_mode="no_fallback", extraction_mode="first_match")

    def validate_ids(self, ids):
        missing = set(ids) - set(self.labels)
        if missing:
            raise ValueError(f"missing gold labels for {len(missing)} problems: {sorted(missing)[:5]}")

    def score(self, problem_id, outcome):
        self.validate_ids([problem_id])
        answer = (outcome.final_answer if outcome.final_answer is not None else extract_answer(outcome.final_text)) if outcome.status == "ok" else None
        if answer is None:
            success = False
        elif self.mode == "exact_test_only":
            success = answer.strip() == self.labels[problem_id].strip()
        else:
            parsed = self._parse_answer(answer)
            success = bool(parsed and self.verify(self.parsed_labels[problem_id], parsed))
        grade = Grade(success, answer, self.version)
        grade.validate()
        return grade

    def describe(self):
        return {"evaluation_version": self.version, "labels_sha256": digest(self.labels), "labels": len(self.labels)}


def label_scorer(config):
    return LabelScorer(config)


class TeamScorer(LabelScorer):
    """Use the same extractor, one-answer vote and math equivalence as teammates."""
    def __init__(self, config):
        import sys
        from .team import repo_version
        root = Path(config["sc_repo"]).resolve()
        revision = repo_version(root)
        sys.path.insert(0, str(root))
        from src.evaluation import math500
        if not Path(math500.__file__).resolve().is_relative_to(root):
            raise ValueError("scorer imported from wrong checkout")
        super().__init__({**config, "mode": "exact_test_only"})
        self.math = math500
        self.version = math500.EVALUATION_VERSION + "/explicit-answer-v2/" + revision
        self.questions = {}
        if config.get("questions"):
            self.questions = {r["problem_id"]: r["question"] for r in read_jsonl(config["questions"])}
        bad = [key for key, value in self.labels.items()
               if not self.math._parse_answer(value, question=self.questions.get(key, ""))]
        if bad:
            raise ValueError(f"unparseable team gold labels: {bad[:5]}")

    def score(self, problem_id, outcome):
        self.validate_ids([problem_id])
        question = self.questions.get(problem_id, "")
        candidate = (outcome.final_answer if outcome.final_answer is not None else
                     self.math.extract_math_answer(outcome.final_text)) if outcome.status == "ok" else None
        voted = self.math.math_majority_vote([candidate], question=question)
        grade = Grade(bool(self.math.math_answers_equivalent(self.labels[problem_id], voted, question=question)),
                      voted, self.version)
        grade.validate()
        return grade

    def describe(self):
        return {**super().describe(), "questions_sha256": digest(self.questions)}


def team_scorer(config):
    return TeamScorer(config)
