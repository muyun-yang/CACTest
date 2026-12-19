"""Validated MC configuration, preflight and initial-policy reference cache."""
import json
import math
from pathlib import Path
import torch
from rl_controller import runtime as base
from rl_controller.contracts import digest, integer
from rl_controller.objective import log_probs
from rl_controller.policy import restore_trainable, trainable_state
from .reward import REWARD_VERSION
from . import ALGORITHM

ACTIONS = ['continue', 'restart', 'branch', 'stop']

DEFAULTS = {"seed": 42, "device": "cpu", "steps": 100, "states_per_batch": 8,
            "learning_rate": 1e-4, "weight_decay": 0.0, "beta": 0.02,
            "max_grad_norm": 1.0, "checkpoint_every": 1,
            "remaining_budget_weight": 0.1, "minimum_remaining_tokens": 1024}


def validate_config(value):
    value = json.loads(json.dumps(value))
    if set(value) != {"algorithm", "actions", "policy", "backend", "scorer", "data", "training"}:
        raise ValueError("unexpected or missing batched MC config sections")
    if value["algorithm"] != ALGORITHM or value["actions"] != ACTIONS:
        raise ValueError("full-action-mc-batched-v1 requires continue/restart/branch/stop in that order")
    if set(value["training"]) - set(DEFAULTS):
        raise ValueError("unknown training setting; GRPO sampling/clipping settings do not apply")
    t = value["training"] = {**DEFAULTS, **value["training"]}
    for key in ("steps", "states_per_batch", "checkpoint_every"):
        integer(t[key], key, 1)
    for key in ("seed", "minimum_remaining_tokens"):
        integer(t[key], key)
    for key in ("learning_rate", "weight_decay", "beta", "max_grad_norm", "remaining_budget_weight"):
        if type(t[key]) not in (int, float) or not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if min(t["learning_rate"], t["max_grad_norm"], t["remaining_budget_weight"]) <= 0:
        raise ValueError("learning rate, gradient cap and budget reward weight must be positive")
    if set(value["data"]) - {"train", "validation", "test", "metadata"} or not value["data"].get("train"):
        raise ValueError("data needs a train path and optional validation/test/metadata paths")
    policy = value["policy"]
    if policy["kind"] not in ("hf", "tiny_test_only"):
        raise ValueError("unknown policy kind")
    if policy["kind"] == "hf":
        for name_key, revision_key in (("model", "revision"), ("solver_tokenizer", "solver_revision")):
            name, revision = policy.get(name_key), policy.get(revision_key)
            if not isinstance(name, str) or not name or not isinstance(revision, str) or not revision:
                raise ValueError(f"HF policy needs {name_key}/{revision_key}")
            if not Path(name).is_dir() and (len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)):
                raise ValueError("use immutable HF commit SHAs or local model directories")
    if policy["kind"] == "tiny_test_only" and value["backend"]["factory"] != "rl_controller.backends:toy_backend":
        raise ValueError("tiny policy is restricted to the synthetic fixture")
    if value["scorer"].get("config", {}).get("mode") == "exact_test_only" and policy["kind"] != "tiny_test_only":
        raise ValueError("exact_test_only is not a production math scorer")
    if value["backend"]["factory"] == "rl_controller.team:team_backend":
        backend = value["backend"]["config"]
        if t["minimum_remaining_tokens"] != 1024 or backend.get("minimum_remaining_tokens", 1024) != 1024:
            raise ValueError("team training requires the 1024-token state gate")
        if backend.get("action_budget") != 512 or backend.get("shared_policy", {}).get("answer_reserve") != 256:
            raise ValueError("team protocol requires 512 action tokens and final 256 answer tokens")
        solver = backend["solver"]
        if (solver["model"], solver["revision"]) != (policy["solver_tokenizer"], policy["solver_revision"]):
            raise ValueError("solver and state-decoding tokenizer must share model/revision")
    # Reward is owned here, not via the GRPO process-global reward binding.
    if value["scorer"]["factory"] == "training_variants.success_only_budget:success_only_scorer":
        raise ValueError("use the normal team_scorer; this trainer applies the correct-only reward itself")
    return value

def preflight(config, backend=None, scorer=None):
    splits, masks, report = base.preflight(config, backend, scorer)
    # Every retained state must support all four counterfactuals. Never silently
    # train on a partial reward vector or replace a missing action by a duplicate.
    for split, split_masks in masks.items():
        if any(any(mask) and not all(mask) for mask in split_masks):
            raise ValueError(f"{split}: eligible state lacks one of the four legal actions")
    report.update(algorithm=ALGORITHM, rollouts_per_state=4, reward_version=REWARD_VERSION)
    return splits, masks, report

def initial_reference(policy, states, masks, reference, parameters, device):
    missing = [(s, m) for s, m in zip(states, masks) if s.state_id not in reference]
    if missing:
        live = trainable_state(policy)
        try:
            restore_trainable(policy, parameters)
            with torch.no_grad():
                for state, mask in missing:
                    reference[state.state_id] = log_probs(policy(policy.prepare([state])),
                        torch.tensor([mask], device=device))[0].cpu()
        finally:
            restore_trainable(policy, live)
    return torch.stack([reference[s.state_id] for s in states]).to(device)

def source_fingerprint():
    root = Path(__file__).parent
    return digest({p.name: p.read_text() for p in sorted(root.glob("*.py"))})
