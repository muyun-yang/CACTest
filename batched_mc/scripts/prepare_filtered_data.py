#!/usr/bin/env python3
"""Prepare the approved fixed-state subset without deleting original data.

Excludes the Bowen cohort and two known parser-incompatible problems, then
uses the existing problem-isolated splitter. The supplied ZIP is data only;
none of its bundled scripts or instructions are executed.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl_controller.contracts import State, assert_disjoint, load_states, read_jsonl, write_json
from rl_controller.data import prepare

BAD_PROBLEMS = {"math_train:precalculus:189", "math_train:precalculus:32"}
BASE = "chen_team_1900_trajectories_v1/"


def write_rows(path, values):
    with path.open("w", encoding="utf-8") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False) + "\n")


def run(args):
    audit = json.loads(args.audit.read_text())
    archive = args.archive or Path(audit["archive"])
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_hash != audit["archive_sha256"] or audit["integrity_issues"]:
        raise ValueError("Archive differs from the audited input, or its integrity audit failed")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    states, gold, state_source = [], {}, {}
    excluded_states = []
    with ExitStack() as stack:
        top = stack.enter_context(zipfile.ZipFile(archive))
        cache = {(): top}

        def archive_at(chain):
            key = tuple(chain)
            if key not in cache:
                parent = archive_at(chain[:-1])
                cache[key] = stack.enter_context(zipfile.ZipFile(io.BytesIO(parent.read(chain[-1]))))
            return cache[key]

        def rows(z, name):
            with z.open(name) as f:
                return [json.loads(line) for line in f if line.strip()]

        index = rows(top, BASE + "problem_index_1900.jsonl")
        bowen_ids = {r["problem_id"] for r in index if r["source"] == "bowen_300"}
        if len(bowen_ids) != 300:
            raise ValueError("Unexpected Bowen cohort")
        reasons = {uid: "bowen_cohort_missing_independent_gold" for uid in bowen_ids}
        reasons.update({uid: "current_team_scorer_cannot_parse_gold" for uid in BAD_PROBLEMS})
        for row in rows(top, BASE + "trajectories/bowen_states_657.jsonl"):
            excluded_states.append({"state_id": row["state_id"], "problem_id": row["problem_id"],
                                    "reason": reasons[row["problem_id"]]})
        for source, schema in audit["source_schemas"].items():
            inner = archive_at(schema["archive_chain"][1:])
            source_path = "!".join([archive.name] + schema["archive_chain"][1:] + [schema["state_file"]])
            for row in rows(inner, schema["state_file"]):
                uid = row["problem_id"]
                if uid in reasons:
                    excluded_states.append({"state_id": row["state_id"], "problem_id": uid, "reason": reasons[uid]})
                    continue
                State.from_dict({k: row[k] for k in State.__dataclass_fields__})
                states.append(row)
                state_source[row["state_id"]] = (source, source_path)
            for row in rows(inner, schema["labels_file"]):
                uid, answer = row["problem_id"], row["gold_answer"]
                if uid in reasons:
                    continue
                if uid in gold and gold[uid] != answer:
                    raise ValueError(f"Conflicting labels for {uid}")
                gold[uid] = answer
        question_rows = rows(top, BASE + "trajectories/hf_1600.jsonl")
    active_problems = {s["problem_id"] for s in states}
    questions = {r["problem_id"]: r["question"] for r in question_rows if r["problem_id"] in active_problems}
    gold = {uid: gold[uid] for uid in active_problems}
    if len(states) != 3539 or len(active_problems) != 1554 or len(excluded_states) != 663:
        raise ValueError("Filtered counts differ from the audited scope")
    expected = {s["state_id"]: {k: s[k] for k in State.__dataclass_fields__} for s in states}
    with tempfile.TemporaryDirectory(prefix=".prepare-filtered-", dir=output.parent) as tmp:
        staging = Path(tmp)
        write_rows(staging / "input_states.jsonl", states)
        write_rows(staging / "input_gold.jsonl", [{"problem_id": uid, "answer": gold[uid]} for uid in sorted(gold)])
        prepared = staging / "prepared"
        manifest = prepare([staging / "input_states.jsonl"], prepared, "train", labels=[staging / "input_gold.jsonl"],
                           train_fraction=args.train_fraction, validation_fraction=args.validation_fraction, seed=args.seed)
        splits = {name: load_states(prepared / (name + ".jsonl")) for name in ("train", "validation", "test")}
        assert_disjoint(**splits)
        actual = {s.state_id: s.to_dict() for group in splits.values() for s in group}
        if actual != expected:
            raise ValueError("Preparation changed state IDs, original token IDs or budgets")
        metadata = list(read_jsonl(prepared / "metadata.jsonl"))
        for row in metadata:
            source, path = state_source[row["state_id"]]
            row["source"] = path
            row["metadata"].update(source_group=source, source_archive_sha256=archive_hash)
        write_rows(prepared / "metadata.jsonl", metadata)
        write_rows(prepared / "questions.jsonl", [{"problem_id": uid, "question": questions[uid]} for uid in sorted(questions)])
        active_index = [r for r in index if r["problem_id"] not in reasons]
        write_rows(prepared / "trajectory_index.jsonl", active_index)
        exclusions = {
            "scope": "Working dataset only; original archive and historical files are unchanged",
            "excluded_problem_count": len(reasons), "excluded_state_count": len(excluded_states),
            "problem_reasons": [{"problem_id": uid, "reason": reasons[uid]} for uid in sorted(reasons)],
            "states": sorted(excluded_states, key=lambda r: r["state_id"]),
        }
        write_json(prepared / "exclusions.json", exclusions)
        # Validate the actual remaining label set using the same scorer as training.
        from rl_controller.scoring import TeamScorer
        scorer = TeamScorer({"sc_repo": str(ROOT / "external/self-consistency"), "labels": str(prepared / "labels.jsonl")})
        scorer.validate_ids(active_problems)
        manifest.update(
            status="data_validated_training_integration_pending", working_split=True,
            cut_policy="existing fixed token cuts preserved; no new semantic cuts",
            sources=sorted({path for _, path in state_source.values()}),
            source_archive=str(archive), source_archive_sha256=archive_hash,
            source_audit=str(args.audit.resolve()), selected_problems=len(active_problems), selected_states=len(states),
            retained_trajectory_index=len(active_index), retained_trajectories_without_fixed_states=len(active_index) - len(active_problems),
            exclusions={"problems": len(reasons), "states": len(excluded_states),
                        "reason_counts_states": dict(Counter(r["reason"] for r in excluded_states))},
            validation={"six_field_states": True, "original_ids_and_budgets_preserved": True,
                        "problem_disjoint_splits": True, "gold_coverage": True, "team_gold_parsing": True,
                        "scorer": scorer.describe(), "real_solver_or_actions_executed": False},
        )
        write_json(prepared / "manifest.json", manifest)
        (prepared / "README.md").write_text(
            "# 临时过滤后的固定切点工作集\n\n"
            "保留1554题、3539个state。暂时排除Bowen全部300题/657个state，"
            "以及precalculus:189、precalculus:32两题/6个state；原始ZIP和历史数据保持原样。\n\n"
            "train.jsonl、validation.jsonl、test.jsonl仅含约定六字段；同题不跨集合。"
            "labels.jsonl为独立标准答案；metadata.jsonl保留来源/模型身份；"
            "exclusions.json记录全部排除原因。questions.jsonl仅供独立评分侧按需使用。\n\n"
            "现有512/1024/2048固定切点不变，未新增语义切点。"
            "具体工作划分比例和随机种子见manifest.json，后续可调整。\n\n"
            "trajectory_index.jsonl保留1598条未排除轨迹的原ZIP位置，其中44题没有现有固定state，"
            "不属于本次3539个训练候选state；该索引不是controller输入。\n\n"
            "数据格式、原始ID/预算保持、标签覆盖、gold解析与按题隔离均已验证；"
            "完整训练仍待新版动作/共同策略/框架门控接入以及GPU环境验证。"
            "没有执行真实action、模型训练或提交远端。\n",
            encoding="utf-8")
        manifest["file_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(prepared.iterdir()) if p.name != "manifest.json"}
        write_json(prepared / "manifest.json", manifest)
        prepared.rename(output)
    print(json.dumps({"output": str(output), "problems": len(active_problems), "states": len(states),
                      "splits": manifest["splits"], "exclusions": manifest["exclusions"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    run(parser.parse_args())
