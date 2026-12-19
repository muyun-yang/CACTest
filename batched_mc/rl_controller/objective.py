"""Masked categorical probabilities (no PPO/GRPO objective)."""
import torch

def log_probs(logits, mask):
    mask = mask.to(device=logits.device, dtype=torch.bool)
    if logits.shape != mask.shape or not mask.any(dim=-1).all():
        raise ValueError("invalid action mask or no legal action")
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite policy logits")
    # Finite sentinel avoids 0 * -inf NaNs in the exact categorical KL.
    return logits.float().masked_fill(~mask, torch.finfo(torch.float32).min).log_softmax(-1)
