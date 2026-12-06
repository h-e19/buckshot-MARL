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


def silence_tag_inputs(first: nn.Linear):
    """Zero the first layer's weights from the seat-tag inputs (the last TAG_OBS numbers).

    A tag the network never trained against then has no effect, instead of a
    random one. Its weights grow only from games where that tag appears.
    Every learner should call this on its first layer.
    """
    import buckshot_env as B
    if first.in_features == B.OBS_LEN:
        with torch.no_grad():
            first.weight[:, B.OBS_LEN - B.TAG_OBS:] = 0.0


class ActorCritic(nn.Module):
    """Shared trunk, two heads: action scores (policy) and 'how well do I finish from here' (value)."""

    def __init__(self, obs_dim, n_actions, hidden=(256, 256)):
        super().__init__()
        self.trunk = mlp([obs_dim, *hidden], out_gain=np.sqrt(2))
        self.trunk.append(nn.ReLU())
        silence_tag_inputs(self.trunk[0])
        self.pi = mlp([hidden[-1], n_actions], out_gain=0.01)  # near-uniform at the start
        self.v = mlp([hidden[-1], 1], out_gain=1.0)

    def forward(self, obs, mask):
        h = self.trunk(obs)
        return masked_logits(self.pi(h), mask), self.v(h).squeeze(-1)

    def value(self, obs):
        return self.v(self.trunk(obs)).squeeze(-1)
