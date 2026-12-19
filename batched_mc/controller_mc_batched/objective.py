"""Differentiate the exact categorical expectation over measured action rewards."""
import math

import torch


def full_action_loss(current, rewards, reference, mask, beta):
    """Inputs are [states, actions]; current/reference contain masked log probabilities.

    Each reward is the within-state/action mean of K terminal observations.
    No action sampling, importance ratio, reward normalization or PPO clipping.
    """
    mask = mask.to(device=current.device, dtype=torch.bool)
    if current.ndim != 2 or any(x.shape != current.shape for x in (rewards, reference, mask)):
        raise ValueError("need matching [states, actions] tensors")
    if not current.shape[0] or not mask.any(-1).all():
        raise ValueError("empty batch or no legal action")
    if not all(torch.isfinite(x).all() for x in (current, rewards, reference)):
        raise ValueError("nonfinite policy, reference or rewards")
    if type(beta) not in (float, int) or not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    rewards = rewards.detach().to(device=current.device, dtype=current.dtype)
    reference = reference.detach().to(device=current.device, dtype=current.dtype)
    probabilities = current.exp().masked_fill(~mask, 0)
    expected = (probabilities * rewards).sum(-1)
    kl = (probabilities * (current - reference)).masked_fill(~mask, 0).sum(-1)
    entropy = -(probabilities * current).sum(-1)
    loss = (-expected + beta * kl).mean()
    return loss, {"loss": loss.detach().item(), "policy_weighted_reward": expected.detach().mean().item(),
                  "kl": kl.detach().mean().item(), "entropy": entropy.detach().mean().item()}
