"""Dataset, component and exact-checkpoint helpers used by batched MC."""
from pathlib import Path
import random
import torch
from .backends import action_mask, factory
from .contracts import assert_disjoint, digest, load_states, read_jsonl
from .policy import trainable_state

def dataset(config):
    splits = {name: load_states(path) for name, path in config["data"].items() if path and name != "metadata"}
    assert_disjoint(**splits)
    states = [s for group in splits.values() for s in group]
    if len({s.state_id for s in states}) != len(states):
        raise ValueError("state_id must be globally unique across splits")
    return splits

def components(config):
    backend = factory(config["backend"]["factory"], config["backend"].get("config", {}))
    scorer = factory(config["scorer"]["factory"], config["scorer"].get("config", {}))
    return backend, scorer

def preflight(config, backend=None, scorer=None):
    splits = dataset(config)
    if backend is None:
        backend, scorer = components(config)
    scorer.validate_ids({s.problem_id for states in splits.values() for s in states})
    if config["data"].get("metadata") and hasattr(backend, "solver"):
        all_states = {s.state_id for states in splits.values() for s in states}
        entries = {r["state_id"]: r["metadata"] for r in read_jsonl(config["data"]["metadata"])}
        if all_states - set(entries):
            raise ValueError("missing state provenance metadata")
        expected = {"model_name": backend.solver.model_name, "model_revision": backend.solver.model_revision(),
                    "tokenizer_fingerprint": backend.solver.tokenizer_fingerprint(),
                    "generation_signature": backend.solver.generation_signature(),
                    "enable_thinking": backend.solver.enable_thinking,
                    "quantization": getattr(backend.solver, "quantization", "none")}
        for sid in all_states:
            for key, target in expected.items():
                recorded = entries[sid].get(key)
                # Missing provenance remains unknown. Do not invent a historical
                # revision for old trajectories or demand that they be regenerated.
                if recorded is not None and recorded != target:
                    raise ValueError(f"{sid}: state provenance {key} differs from solver; use a compatible environment, do not delete metadata")
    masks, report = {}, {}
    for name, states in splits.items():
        threshold = config.get("training", {}).get("minimum_remaining_tokens", 1024)
        masks[name] = [action_mask(backend, state, config["actions"]) if state.remaining >= threshold
                       else [False] * len(config["actions"]) for state in states]
        active = sum(any(mask) for mask in masks[name])
        report[name] = {"states": len(states), "problems": len({s.problem_id for s in states}),
                        "eligible_states": active, "ineligible_states": len(states) - active,
                        "minimum_remaining_tokens": threshold,
                        "budget_filtered_states": sum(s.remaining < threshold for s in states),
                        "legal_actions": {a: sum(mask[i] for mask in masks[name]) for i, a in enumerate(config["actions"])}}
    if not report["train"]["eligible_states"]:
        raise ValueError("no eligible training states")
    report.update(backend=backend.describe(), scorer=scorer.describe())
    return splits, masks, report

def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rng_state():
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(value):
    random.setstate(value["python"])
    torch.set_rng_state(value["torch"].cpu())
    if value["cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("CUDA checkpoint needs CUDA for reproducible resume")
        torch.cuda.set_rng_state_all(value["cuda"])

def source_fingerprint():
    root = Path(__file__).parent
    return digest({p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py"))})

def save_checkpoint(path, policy, optimizer, step, config, identity, reference, run_id, reference_parameters=None):
    data = {"version": 1, "step": step, "config": config, "identity": identity,
            "run_id": run_id, "policy": trainable_state(policy), "optimizer": optimizer.state_dict(),
            "reference": reference, "reference_parameters": reference_parameters, "rng": rng_state()}
    temporary = Path(str(path) + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)

def load_checkpoint(path):
    # Checkpoints are locally generated trusted artifacts (Python RNG contains tuples).
    return torch.load(path, map_location="cpu", weights_only=False)
