"""Rollout adapters. Production implementations never receive a scorer or labels."""
from __future__ import annotations

from dataclasses import asdict
import importlib
import json
import urllib.request

from .contracts import Outcome, digest


def factory(spec, config):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)(config)


def action_mask(backend, state, actions):
    payload = state.to_dict()
    before = digest(payload)
    allowed = backend.allowed_actions(payload)
    if digest(payload) != before:
        raise ValueError("backend mutated input state during eligibility check")
    if not isinstance(allowed, list) or any(not isinstance(a, str) or not a for a in allowed) or len(set(allowed)) != len(allowed):
        raise ValueError("backend returned invalid/unknown allowed actions")
    return [action in allowed for action in actions]


def execute(backend, state, action, seed, rollout_id):
    payload = state.to_dict()
    before = digest(payload)
    # Team backends may seed torch/Python globally; isolate solver randomness
    # from subsequent controller sampling and checkpoint RNG state.
    from .runtime import rng_state, restore_rng
    rng = rng_state()
    try:
        result = backend.run(payload, action, seed=seed, rollout_id=rollout_id)
    finally:
        restore_rng(rng)
    if digest(payload) != before:
        raise ValueError("backend mutated the original input state")
    outcome = result if isinstance(result, Outcome) else Outcome.from_dict(result)
    outcome.validate(state, action, seed, rollout_id, backend.protocol_id)
    return outcome


class HTTPBackend:
    """POST /eligible, POST /rollout; no retries that could duplicate paid compute."""

    def __init__(self, config):
        self.url = config["url"].rstrip("/")
        self.protocol_id = config["protocol_id"]
        self.timeout = config.get("timeout", 3600)

    def _post(self, path, body):
        request = urllib.request.Request(self.url + path,
            data=json.dumps({"protocol_id": self.protocol_id, **body}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def allowed_actions(self, state):
        result = self._post("/eligible", {"state": state})
        if result["protocol_id"] != self.protocol_id:
            raise ValueError("eligibility protocol mismatch")
        return result["allowed_actions"]

    def run(self, state, action, *, seed, rollout_id):
        return self._post("/rollout", {"state": state, "action": action, "seed": seed, "rollout_id": rollout_id})

    def describe(self):
        return {"type": "http", "url": self.url, "protocol_id": self.protocol_id}


def http_backend(config):
    return HTTPBackend(config)


class ToyBackend:
    """Synthetic CPU fixture only; deliberately not a real action implementation."""
    protocol_id = "synthetic-test-v1"

    def __init__(self, config):
        self.actions = config.get("actions", ["continue", "restart", "branch", "stop"])

    def allowed_actions(self, state):
        return self.actions if state["total_budget"] - state["spent_tokens"] >= 4 else []

    def run(self, state, action, *, seed, rollout_id):
        # No gold access: toy environment's rule is fixed and independent of label loading.
        correct = action == self.actions[0]
        text = "Final answer: " + ("1" if correct else "0")
        count = 1 + self.actions.index(action)
        return asdict(Outcome(rollout_id, state["state_id"], action, seed, self.protocol_id,
            "ok", text, "synthetic", count, 0, count, state["spent_tokens"] + count,
            [{"kind": "generated", "token_ids": [10] * count, "phase": "finish", "path_id": "main"}]))

    def describe(self):
        return {"type": "synthetic", "protocol_id": self.protocol_id, "actions": self.actions}


def toy_backend(config):
    return ToyBackend(config)
