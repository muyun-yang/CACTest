"""Text-aware HF classifier policy and tiny CPU fixture with identical API."""
from __future__ import annotations

from pathlib import Path
import hashlib
import torch
from torch import nn

from .contracts import integer, write_json


class ActionMLP(nn.Sequential):
    """FP32 trainable head over frozen/mixed-precision backbone features."""
    def forward(self, hidden):
        return super().forward(hidden.to(dtype=self[0].weight.dtype))


def mlp_head(hidden_size, action_count, settings):
    """Two nonlinear hidden layers; zero dropout for sampling/PPO consistency."""
    if set(settings) - {"hidden_sizes"}:
        raise ValueError("MLP head only accepts hidden_sizes")
    widths = settings.get("hidden_sizes", [512, 128])
    if not isinstance(widths, list) or len(widths) != 2:
        raise ValueError("MLP head requires exactly two hidden layers")
    for width in widths:
        integer(width, "MLP hidden width", 1)
    layers = [nn.LayerNorm(hidden_size)]
    for incoming, outgoing in zip([hidden_size] + widths[:-1], widths):
        layers.extend([nn.Linear(incoming, outgoing), nn.GELU()])
    layers.append(nn.Linear(widths[-1], action_count))
    return ActionMLP(*layers)


class TinyPolicy(nn.Module):
    """Budget-only fixture to test RL, not a semantic controller for experiments."""
    def __init__(self, config, actions):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, len(actions)))

    def prepare(self, states):
        return torch.tensor([[s.spent_tokens / s.total_budget, s.remaining / s.total_budget,
                              len(s.prefix_ids) / s.total_budget, len(s.prompt_ids) / 4096]
                             for s in states], dtype=torch.float32)

    def forward(self, inputs):
        return self.net(inputs.to(next(self.parameters()).device))

    def describe(self):
        return {"type": "tiny_test_only", "features": "budget-v1"}


class HFPolicy(nn.Module):
    def __init__(self, config, actions):
        super().__init__()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.settings, self.actions = config, actions
        model_name, revision = config["model"], config["revision"]
        dtype = getattr(torch, config.get("dtype", "float32"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=False)
        self.solver_tokenizer = AutoTokenizer.from_pretrained(config["solver_tokenizer"],
            revision=config["solver_revision"], trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.pad_token_id is None:
            raise ValueError("controller tokenizer needs a pad or eos token")
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision,
            num_labels=len(actions), torch_dtype=dtype, trust_remote_code=False,
            id2label=dict(enumerate(actions)), label2id={a: i for i, a in enumerate(actions)})
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.config.use_cache = False
        # Qwen sequence classification scores the final-layer token vectors and
        # selects the last nonpadding position. The whole score module is now
        # an MLP, replacing the original single linear classifier.
        self.head_settings = {"hidden_sizes": [512, 128], **config.get("head", {})}
        self.model.score = mlp_head(self.model.config.hidden_size, len(actions), self.head_settings).to(
            device=next(self.model.parameters()).device, dtype=torch.float32)
        self.model.requires_grad_(False)
        if config.get("lora", True):
            from peft import LoraConfig, TaskType, get_peft_model
            self.model = get_peft_model(self.model, LoraConfig(task_type=TaskType.SEQ_CLS,
                r=config.get("lora_rank", 8), lora_alpha=config.get("lora_alpha", 16),
                lora_dropout=0.0, target_modules=config.get("target_modules", ["q_proj", "v_proj"]),
                modules_to_save=["score"]))
        else:
            self.model.score.requires_grad_(True)
        if config.get("gradient_checkpointing", True):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
            if hasattr(module, "attention_dropout"):
                module.attention_dropout = 0.0
        # Dropout must be off in both sampling and PPO recomputation. eval() does
        # not disable gradients, unlike inference_mode/no_grad.
        self.eval()

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prepare(self, states):
        rows = []
        limit = self.settings.get("max_length", 4096)
        for state in states:
            # These IDs are decoded only for policy reading. Solver input remains
            # the untouched original token arrays in State.
            question = self.solver_tokenizer.decode(state.prompt_ids, skip_special_tokens=False)
            prefix = self.solver_tokenizer.decode(state.prefix_ids, skip_special_tokens=False)
            head = self._encode("Choose the next reasoning action.\nActions: " + ", ".join(self.actions) + "\nProblem prompt:\n")
            qids = self._encode(question)
            middle = self._encode("\nVisible reasoning prefix:\n")
            pids = self._encode(prefix)
            tail = self._encode(f"\nTotal budget: {state.total_budget}; spent: {state.spent_tokens}; remaining: {state.remaining}.\nAction:")
            room = limit - len(head + qids + middle + tail)
            if room < 1:
                raise ValueError(f"{state.state_id}: full problem prompt exceeds controller max_length; increase it")
            # Preserve full question, most recent reasoning, and budget footer.
            rows.append({"input_ids": head + qids + middle + tail if not pids else head + qids + middle + pids[-room:] + tail})
        return self.tokenizer.pad(rows, padding=True, return_tensors="pt")

    def forward(self, inputs):
        # Enable activation checkpointing on gradient passes. All dropout above
        # is zero, so sampling and recomputation still use the same policy.
        self.model.train(torch.is_grad_enabled())
        inputs = {key: value.to(next(self.parameters()).device) for key, value in inputs.items()}
        return self.model(**inputs).logits

    def describe(self):
        return {"type": "hf", "settings": self.settings,
                "resolved_model_revision": getattr(self.model.config, "_commit_hash", None),
                "resolved_solver_revision": self.solver_tokenizer.init_kwargs.get("_commit_hash"),
                "local_model_files": local_model_fingerprint(self.settings["model"]),
                "input_format": "full-question-prefix-tail-budget-v1",
                "head": {"type": "layernorm-mlp-v2", "input_size": self.model.config.hidden_size,
                         "hidden_sizes": self.head_settings["hidden_sizes"], "output_size": len(self.actions),
                         "activation": "gelu", "dropout": 0.0, "dtype": "float32"},
                "trainable_lora_parameters": sum(p.numel() for n, p in self.named_parameters()
                                                  if p.requires_grad and "lora_" in n),
                "trainable_head_parameters": sum(p.numel() for n, p in self.named_parameters()
                                                  if p.requires_grad and "score" in n),
                "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def export(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        write_json(Path(path) / "controller_policy.json", {"policy": self.settings, "actions": self.actions,
            "head": self.describe()["head"], "loader": "rl_controller.policy:HFPolicy"})


def build_policy(config, actions):
    kind = config["kind"]
    if kind not in ("tiny_test_only", "hf"):
        raise ValueError("policy kind must be hf or tiny_test_only")
    cls = TinyPolicy if kind == "tiny_test_only" else HFPolicy
    return cls(config, actions)


def trainable_state(policy):
    # Frozen pretrained weights are identified by immutable revision/local digest.
    return {name: parameter.detach().cpu().clone() for name, parameter in policy.named_parameters()
            if parameter.requires_grad}


def restore_trainable(policy, values):
    parameters = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    if set(parameters) != set(values):
        raise ValueError("checkpoint trainable parameter names mismatch")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(values[name].to(parameter.device))


def local_model_fingerprint(name):
    root = Path(name)
    if not root.is_dir():
        return None
    results = {}
    for path in sorted(root.glob("*")):
        if path.is_file() and path.suffix in (".json", ".safetensors", ".bin", ".model"):
            value = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    value.update(chunk)
            results[path.name] = value.hexdigest()
    return results
