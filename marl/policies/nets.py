"""Network building blocks shared by all learners (lane B owns this file)."""
import numpy as np
import torch
from torch import nn

MASKED = -1e8  # logit for illegal actions: probability ~0, but no inf/NaN in the maths


def mlp(sizes, out_gain=1.0):
    """Plain ReLU MLP with orthogonal init. sizes = [in, hidden..., out]."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        lin = nn.Linear(a, b)
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, out_gain if last else np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.bool(), logits, torch.full_like(logits, MASKED))


class ActorCritic(nn.Module):
    """Shared trunk, two heads: action scores (policy) and 'how well do I finish from here' (value)."""

    def __init__(self, obs_dim, n_actions, hidden=(256, 256)):
        super().__init__()
        self.trunk = mlp([obs_dim, *hidden], out_gain=np.sqrt(2))
        self.trunk.append(nn.ReLU())
        self.pi = mlp([hidden[-1], n_actions], out_gain=0.01)  # near-uniform at the start
        self.v = mlp([hidden[-1], 1], out_gain=1.0)

    def forward(self, obs, mask):
        h = self.trunk(obs)
        return masked_logits(self.pi(h), mask), self.v(h).squeeze(-1)

    def value(self, obs):
        return self.v(self.trunk(obs)).squeeze(-1)
