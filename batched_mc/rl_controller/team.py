"""Adapters for the current team action repositories (kept unmodified)."""
from __future__ import annotations

from dataclasses import asdict
import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .contracts import Outcome, State, digest, integer
from .completion import NaturalCompletion, thinking_closed
from .branch_completion import (BRANCH_COMPLETION_PROTOCOL, FALLBACK_HEADER, FALLBACK_TAIL,
                                BranchCompletion, fallback_controls)
from .stop import DEFAULT_FORCE_TEXT, STOP_PROTOCOL, stop_action, stop_available


def repo_version(path):
    path = Path(path).resolve()
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError(f"team checkout is dirty; restore the pinned clean checkout before training: {path}")
    return head


class HFSolver:
    """One frozen solver, shared by Continue/Restart/Stop/Branch; lazy weight load."""
    def __init__(self, config):
        import torch
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        self.settings = config
        cache = {"cache_dir": config["cache_dir"]} if config.get("cache_dir") else {}
        self.tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], **cache)
        self.model_name, self.enable_thinking = config["model"], True
        self.think_start_id = self.single_token("<think>")
        self.think_end_id = self.single_token("</think>")
        try:
            generation = GenerationConfig.from_pretrained(config["model"], revision=config["revision"], **cache)
        except OSError:
            generation = GenerationConfig.from_model_config(AutoConfig.from_pretrained(
                config["model"], revision=config["revision"], **cache))
        eos = generation.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        if not self.eos_ids:
            self.eos_ids = {self.tokenizer.eos_token_id} - {None}
        if not self.eos_ids:
            raise ValueError("solver needs configured EOS token IDs")
        # SC's bridge and provenance checks need config/dtype, not model weights.
        self.model = SimpleNamespace(generation_config=generation,
                                     dtype=getattr(torch, config.get("dtype", "bfloat16")))
        self.loaded = False

    def single_token(self, text):
        ids = self.encode(text)
        if len(ids) != 1:
            raise ValueError(f"expected Qwen single token for {text}")
        return ids[0]

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def decode_clean(self, ids):
        return self.decode(ids, True)

    def model_revision(self):
        return self.settings["revision"]

    def tokenizer_fingerprint(self):
        if not hasattr(self, "_tokenizer_fingerprint"):
            import hashlib
            import json
            # Match the actual SC/BF provenance serialization, including spaces.
            value = {"vocab": self.tokenizer.get_vocab(), "chat_template": self.tokenizer.chat_template,
                     "special_tokens": self.tokenizer.special_tokens_map}
            self._tokenizer_fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self._tokenizer_fingerprint

    def generation_signature(self):
        import hashlib
        import json
        from importlib.metadata import version
        # Match src.backends.transformers_backend exactly. A settings-only hash
        # would hide changes in actual generation defaults or software versions.
        data = {"generation_config": self.model.generation_config.to_dict(),
                "transformers": version("transformers"), "torch": version("torch"),
                "dtype": str(self.model.dtype)}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def generate(self, prefix, limit, seed, stop_on_think_end=False, *, temperature=0.6,
                 top_p=0.95, top_k=20, suppress_tokens=()):
        import time
        import torch
        from transformers import AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
        if limit < 1:
            raise ValueError("generation limit must be positive")
        if not self.loaded:
            expected_signature = self.generation_signature()
            self.model = AutoModelForCausalLM.from_pretrained(self.settings["model"],
                revision=self.settings["revision"], torch_dtype=getattr(torch, self.settings.get("dtype", "bfloat16")),
                **({"cache_dir": self.settings["cache_dir"]} if self.settings.get("cache_dir") else {}))
            self.model = self.model.to(self.settings["device"]).eval().requires_grad_(False)
            if self.generation_signature() != expected_signature:
                raise ValueError("loaded solver generation configuration differs from preflight; no rollout executed")
            self.loaded = True
        if len(prefix) + limit > self.model.config.max_position_embeddings:
            raise ValueError("solver context length exceeded")
        end_id = self.think_end_id

        class StopThinking(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return input_ids[:, -1].eq(end_id)

        options = {"do_sample": True, "max_new_tokens": limit, "temperature": temperature,
                   "top_p": top_p, "top_k": top_k, "eos_token_id": sorted(self.eos_ids),
                   "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id}
        if suppress_tokens:
            options["suppress_tokens"] = sorted(suppress_tokens)
        if stop_on_think_end:
            options["stopping_criteria"] = StoppingCriteriaList([StopThinking()])
        started = time.monotonic()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            inputs = torch.tensor([prefix], device=self.model.device)
            result = self.model.generate(inputs, **options)
        ids = result[0, len(prefix):].tolist()
        reason = "think_end" if stop_on_think_end and ids[-1:] == [end_id] else "eos" if ids and ids[-1] in self.eos_ids else "length"
        return SimpleNamespace(ids=ids, reason=reason, seconds=time.monotonic() - started)

    def continue_from_state(self, state, num_samples, max_new_tokens, seed):
        outputs = [self.generate(list(state.prompt_token_ids + state.prefix_token_ids), max_new_tokens,
                    (seed + i) % 2**32, temperature=state.temperature, top_p=state.top_p, top_k=state.top_k)
                   for i in range(num_samples)]
        full = [list(state.prefix_token_ids) + o.ids for o in outputs]
        return {"responses": [self.decode_clean(ids) for ids in full], "raw_responses": [self.decode(ids) for ids in full],
                "generated_tokens": [len(o.ids) for o in outputs], "generated_token_ids": [o.ids for o in outputs],
                "response_token_ids": full, "finish_reasons": ["eos" if o.reason == "eos" else "length" for o in outputs],
                "has_thinking_end": [self.think_end_id in ids for ids in full],
                "latency": sum(o.seconds for o in outputs), "input_tokens": len(state.prompt_token_ids + state.prefix_token_ids)}


class TeamBackend:
    """Bind the reviewed action APIs to one budgeted, frozen-solver completion."""
    def __init__(self, config, solver=None):
        allowed = {"bf_repo", "ar_repo", "sc_repo", "solver", "action_budget",
                   "minimum_remaining_tokens", "sampling", "branch", "shared_policy"}
        if set(config) - allowed:
            raise ValueError(f"obsolete/unknown team settings: {sorted(set(config) - allowed)}")
        self.action_budget = config.get("action_budget", 512)
        self.minimum_remaining = config.get("minimum_remaining_tokens", 1024)
        integer(self.action_budget, "action_budget", 1)
        integer(self.minimum_remaining, "minimum_remaining_tokens", 1)
        if self.action_budget != 512 or self.minimum_remaining != 1024:
            raise ValueError("agreed team protocol requires action_budget=512 and minimum_remaining_tokens=1024")
        self.sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, **config.get("sampling", {})}
        if set(self.sampling) != {"temperature", "top_p", "top_k"}:
            raise ValueError("unknown sampling settings")
        self.branch_settings = {"num_branches": 2, "selector_budget": 256,
            "selector_max_new_tokens": 32, "invalid_selection_policy": "all_branches_to_shared_policy",
            **config.get("branch", {})}
        if set(self.branch_settings) != {"num_branches", "selector_budget", "selector_max_new_tokens", "invalid_selection_policy"}:
            raise ValueError("unknown Branch settings")
        integer(self.branch_settings["num_branches"], "num_branches", 2)
        for key in ("selector_budget", "selector_max_new_tokens"):
            integer(self.branch_settings[key], key, 1)
        if self.branch_settings["selector_budget"] > self.action_budget:
            raise ValueError("selector_budget must be included in the 512-token action cap")
        if self.branch_settings["invalid_selection_policy"] != "all_branches_to_shared_policy":
            raise ValueError("agreed Branch fallback passes all candidate content to shared completion")
        roots = {key: Path(config[key]).resolve() for key in ("bf_repo", "ar_repo", "sc_repo")}
        self.revisions = {key: repo_version(path) for key, path in roots.items()}
        for path in roots.values():
            sys.path.insert(0, str(path))
        self.bf = importlib.import_module("sllm_exp.controller_actions")
        self.ar = importlib.import_module("adaptive_restart.actions")
        self.sc = importlib.import_module("src.methods.controller_branch")
        self.selector = importlib.import_module("src.methods.branch_rollout")
        self.math = importlib.import_module("src.evaluation.math500")
        for module, root in ((self.bf, roots["bf_repo"]), (self.ar, roots["ar_repo"]),
                             (self.sc, roots["sc_repo"]), (self.selector, roots["sc_repo"]),
                             (self.math, roots["sc_repo"])):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ValueError("Python module collision with another team checkout")
        # Upstream validates finite sampling parameters. Its reserve of one is
        # inert here: our 1024 gate leaves >=512 after any 512-token action.
        self.protocol = self.ar.ActionProtocol(delta=self.action_budget,
            min_shared_policy_tokens=1, restart_mode="informed", **self.sampling)
        self.solver = solver or HFSolver(config["solver"])
        if (self.solver.think_start_id, self.solver.think_end_id) != (self.ar.THINK_START, self.ar.THINK_END):
            raise ValueError("team Restart hardcodes Qwen3 tokens; tokenizer does not match")
        completion = {"answer_reserve": 256, **config.get("shared_policy", {})}
        if set(completion) - {"answer_reserve", "natural_prompt", "force_prompt"}:
            raise ValueError("unknown shared-policy settings")
        if type(completion["answer_reserve"]) is not int or completion["answer_reserve"] != 256:
            raise ValueError("agreed completion protocol reserves the final 256 tokens")
        self.shared_policy = NaturalCompletion(self.solver, answer_extractor=self.math.extract_math_answer,
                                               sampling=self.sampling, **completion)
        # Control cost does not depend on state/candidate content. Compute it
        # once; do not decode/reencode every training state during eligibility.
        empty = SimpleNamespace(prompt_token_ids=(), prefix_token_ids=())
        selector_prompt = self.selector.build_selector_prompt(empty, self.solver,
            [[] for _ in range(self.branch_settings["num_branches"])])
        self.selector_control_tokens = len(selector_prompt["inserted_ids"])
        self.fallback_control_tokens = sum(len(p) for p in fallback_controls(self.solver, self.branch_settings["num_branches"]))
        if self.fallback_control_tokens > self.minimum_remaining - self.action_budget - self.shared_policy.answer_reserve:
            raise ValueError("Branch fallback controls cannot fit the guaranteed shared-policy budget")
        self.branch_fallback = {"protocol": BRANCH_COMPLETION_PROTOCOL, "header": FALLBACK_HEADER,
                                "tail": FALLBACK_TAIL, "control_tokens": self.fallback_control_tokens}
        self.settings = {**config, "action_budget": self.action_budget,
            "minimum_remaining_tokens": self.minimum_remaining, "sampling": self.sampling,
            "branch": self.branch_settings, "shared_policy": self.shared_policy.describe()}
        self.protocol_id = "team-single-decision-v4/" + digest({"settings": self.settings,
            "revisions": self.revisions, "stop_protocol": STOP_PROTOCOL,
            "branch_completion": self.branch_fallback})[:16]

    def describe(self):
        return {"type": "team", "protocol_id": self.protocol_id, "revisions": self.revisions,
                "settings": self.settings, "scorer_version": self.math.EVALUATION_VERSION,
                "solver_generation_signature": self.solver.generation_signature(),
                "selector_control_tokens": self.selector_control_tokens,
                "fallback_control_tokens": self.fallback_control_tokens,
                "branch_fallback": self.branch_fallback,
                "stop_protocol": STOP_PROTOCOL, "action_budget": self.action_budget,
                "minimum_remaining_tokens": self.minimum_remaining,
                "shared_policy": self.shared_policy.describe()}

    def allowed_actions(self, state):
        source = State.from_dict(state)
        if source.remaining < self.minimum_remaining or any(t in self.solver.eos_ids for t in source.prefix_ids):
            return []
        actions = ["stop"] if stop_available(state, self.solver, action_budget=self.action_budget) else []
        if thinking_closed(self.solver, source.prompt_ids, source.prefix_ids):
            return actions
        actions.append("continue")
        if not self.ar.earlier_attempt(source.prefix_ids) or self.ar.IM_END in source.prompt_ids:
            _, note_tokens, _, _ = self.ar.restart_context(self.solver, self.protocol, state)
            if note_tokens < self.action_budget:
                actions.append("restart")
        k, cost = self.branch_settings["num_branches"], self.selector_control_tokens
        if cost < self.branch_settings["selector_budget"] and cost + k + 1 <= self.action_budget:
            actions.append("branch")
        return actions

    @staticmethod
    def _events(traces):
        events = []
        for trace in traces:
            phase = "action" if trace["phase"] in {"action", "restart", "branch", "selector"} else "finish"
            path = str(trace["branch_index"]) if "branch_index" in trace else trace["phase"]
            generated, inserted = trace["delta_generated_tokens"], trace["delta_inserted_tokens"]
            integer(generated, "trace generated count")
            integer(inserted, "trace inserted count")
            if trace["delta_charged_tokens"] != generated + inserted:
                raise ValueError("team trace has inconsistent charges")
            for kind, count, field in (("generated", generated, "generated_ids"),
                                       ("inserted", inserted, "inserted_ids")):
                if field in trace and len(trace[field]) != count:
                    raise ValueError("team trace token IDs differ from its reported count")
                if count:
                    # AR/SC deliberately export only cost summaries. Preserve
                    # that evidence boundary instead of inventing token arrays.
                    detail = {"token_ids": list(trace[field])} if field in trace else {"count": count}
                    events.append({"kind": kind, **detail, "phase": phase, "path_id": path})
        return events

    def run(self, state, action, *, seed, rollout_id):
        if action not in self.allowed_actions(state):
            raise ValueError("selected action is ineligible; resample an eligible state before rollout")
        if action == "stop":
            raw = stop_action(state, self.solver, action_budget=self.action_budget, seed=seed,
                              force_text=DEFAULT_FORCE_TEXT, **self.sampling)
            events = raw["events"]
        elif action == "continue":
            raw = self.bf.continue_action(state, self.solver, action_budget=self.action_budget,
                seed=seed, finish=True, common_policy=self.shared_policy,
                sc_repo=Path(self.settings["sc_repo"]), **self.sampling)
            events = self._events(raw["traces"])
        elif action == "restart":
            raw = self.ar.run_action(self.solver, state, action="restart", protocol=self.protocol,
                                    shared_policy=self.shared_policy, seed=seed)
            events = self._events(raw["traces"])
        elif action == "branch":
            branch = {k: v for k, v in self.branch_settings.items() if k != "invalid_selection_policy"}
            completion = BranchCompletion(self.solver, self.shared_policy, branch["num_branches"])
            raw = self.sc.branch_action(state, completion, shared_policy=completion.finish,
                action_budget=self.action_budget, min_shared_policy_tokens=1, seed=seed, **branch, **self.sampling)
            if completion.used_fallback:
                raw["finish_reason"] = "invalid_selector_all_branches/" + raw["finish_reason"]
            events = self._events(raw["traces"])
        else:
            raise ValueError(f"unsupported action: {action}")
        if raw["status"] != "ok" or not raw.get("done"):
            raise RuntimeError(f"team action returned nonterminal result: {raw.get('finish_reason')}")
        action_cost = sum(len(e["token_ids"]) if "token_ids" in e else e["count"]
                          for e in events if e["phase"] == "action")
        if action_cost > self.action_budget:
            raise ValueError("action exceeded the agreed 512-token aggregate cap")
        text = raw.get("final_text") or ""
        answer = raw.get("final_answer")
        # Extractors can return an empty string after a truncated final label.
        # This is a terminal no-answer result, not an execution failure.
        if isinstance(answer, str) and not answer.strip():
            answer = None
        return asdict(Outcome(rollout_id, state["state_id"], action, seed, self.protocol_id,
            "ok" if text.strip() or answer is not None else "abstain", text, raw["finish_reason"],
            raw["delta_generated_tokens"], raw["delta_inserted_tokens"], raw["delta_charged_tokens"],
            raw["total_charged_tokens"], events, answer))


def team_backend(config):
    return TeamBackend(config)
