"""Rainbow DQN with action masking (lane C).

DQN (marl/learners/dqn.py) with the five upgrades of Hessel et al. 2018 on top
of its Double-DQN targets:

    distributional  the network predicts, for every action, a probability over
                    `atoms` evenly spaced final rewards from v_min to v_max
                    (C51), not one number; its Q-value is that distribution's mean
    dueling         one stream says how good the position is, another how much
                    better each action is; they add up per atom
    noisy layers    both streams' layers carry learned weight noise, which does
                    the exploring: no epsilon. Evaluation (explore=False) uses
                    the noise-free weights
    n-step returns  each stored move looks n of the seat's own moves ahead,
                    summing their discounted rewards, before bootstrapping
    prioritised     moves the network got most wrong are replayed more often
    replay          (marl/replay.py), with importance weights against the bias

Illegal actions are masked as in DQN: they are never chosen now or as the
look-ahead action. Rewards are finishing-place rewards in [-1, 1], so the
default support [-1, 1] covers every return.

Seat tags: every slot in buckshot_env.TAG_NAMES is taken, so Rainbow sits at
mixed tables tagged "dqn", the agent family it belongs to.
"""
import copy
import json
import os
from collections import deque
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from marl.checkpoint import register
from marl.policies.nets import masked_logits, mlp, silence_tag_inputs
from marl.replay import PrioritizedReplayBuffer

DEFAULTS = dict(
    hidden=[256, 256],
    lr=1e-4,
    adam_eps=1.5e-4,       # Rainbow paper's Adam epsilon
    gamma=0.99,            # per own move, as for DQN and PPO
    n_step=3,              # own moves each stored row looks ahead
    atoms=51,              # points on the return distribution
    v_min=-1.0,            # support of the return distribution: last place ...
    v_max=1.0,             # ... to first place
    noise_std=0.5,         # starting noise scale of the noisy layers
    buffer=200_000,        # transitions kept
    batch=256,
    warmup=20_000,         # transitions in the buffer before learning starts
    train_every=64,        # one gradient step per this many new transitions
    learn_every=4_096,     # transitions between learning rounds; also how often it logs
    target_every=2_000,    # gradient steps between target-network refreshes
    alpha=0.5,             # how strongly priorities skew sampling (0 = uniform)
    beta_start=0.4,        # importance-weight correction, rising linearly ...
    beta_moves=5_000_000,  # ... to 1 over this many learner moves
    max_grad_norm=10.0,
    seed=0,
)


class NoisyLinear(nn.Module):
    """Linear layer with learned, factorised Gaussian weight noise (Fortunato et al. 2018)."""

    def __init__(self, n_in, n_out, std0=0.5):
        super().__init__()
        self.n_in, self.n_out, self.noisy = n_in, n_out, True
        r = 1 / np.sqrt(n_in)
        self.w_mu = nn.Parameter(torch.empty(n_out, n_in).uniform_(-r, r))
        self.w_sigma = nn.Parameter(torch.full((n_out, n_in), std0 * r))
        self.b_mu = nn.Parameter(torch.empty(n_out).uniform_(-r, r))
        self.b_sigma = nn.Parameter(torch.full((n_out,), std0 * r))
        self.register_buffer("eps_in", torch.zeros(n_in))
        self.register_buffer("eps_out", torch.zeros(n_out))

    def reset_noise(self, gen=None):
        def f(n):
            x = torch.randn(n, generator=gen)
            return x.sign() * x.abs().sqrt()
        self.eps_in.copy_(f(self.n_in))
        self.eps_out.copy_(f(self.n_out))

    def forward(self, x):
        if not self.noisy:
            return F.linear(x, self.w_mu, self.b_mu)
        w = self.w_mu + self.w_sigma * torch.outer(self.eps_out, self.eps_in)
        return F.linear(x, w, self.b_mu + self.b_sigma * self.eps_out)


class RainbowNet(nn.Module):
    """Plain ReLU trunk, then noisy value and advantage streams.

    forward(obs) -> log-probabilities over the atoms, shape (B, n_actions, atoms).
    """

    def __init__(self, obs_dim, n_actions, hidden=(256, 256), atoms=51, noise_std=0.5):
        super().__init__()
        self.n_actions, self.atoms = n_actions, atoms
        self.trunk = mlp([obs_dim, *hidden], out_gain=np.sqrt(2))
        self.trunk.append(nn.ReLU())
        silence_tag_inputs(self.trunk[0])
        self.value = NoisyLinear(hidden[-1], atoms, noise_std)
        self.adv = NoisyLinear(hidden[-1], n_actions * atoms, noise_std)

    def forward(self, obs):
        h = self.trunk(obs)
        v = self.value(h).view(-1, 1, self.atoms)
        a = self.adv(h).view(-1, self.n_actions, self.atoms)
        return F.log_softmax(v + a - a.mean(1, keepdim=True), -1)

    def noisy_layers(self):
        return [m for m in self.modules() if isinstance(m, NoisyLinear)]

    def set_noisy(self, on):
        for m in self.noisy_layers():
            m.noisy = on

    def reset_noise(self, gen=None):
        for m in self.noisy_layers():
            m.reset_noise(gen)


@register("rainbow")
class RainbowPolicy:
    learning = True
    tag = "dqn"  # no free slot in TAG_NAMES; see the module docstring

    def __init__(self, name, obs_dim, n_actions, hidden=(256, 256), atoms=51, v_min=-1.0, v_max=1.0,
                 noise_std=0.5, seed=0):
        self.name = name
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, list(hidden)
        self.atoms, self.v_min, self.v_max, self.noise_std = atoms, v_min, v_max, noise_std
        self.seed = seed
        self.gen = torch.Generator().manual_seed(seed)  # all noise draws, so runs repeat
        self.support = torch.linspace(v_min, v_max, atoms)
        self.net = RainbowNet(obs_dim, n_actions, self.hidden, atoms, noise_std)
        self.net.reset_noise(self.gen)

    def q_values(self, obs):
        return (self.net(obs).exp() * self.support).sum(-1)

    @torch.no_grad()
    def act(self, obs, mask, explore=True):
        """Greedy over legal actions; with explore, under a fresh draw of the weight noise."""
        self.net.set_noisy(explore)
        if explore:
            self.net.reset_noise(self.gen)
        q = masked_logits(self.q_values(torch.as_tensor(obs, dtype=torch.float32)), torch.as_tensor(mask))
        a = q.argmax(-1).numpy()
        return a, [{} for _ in a]

    def save(self, path):
        torch.save(self.net.state_dict(), os.path.join(path, "weights.pt"))
        with open(os.path.join(path, "arch.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                       "hidden": self.hidden, "atoms": self.atoms, "v_min": self.v_min, "v_max": self.v_max,
                       "noise_std": self.noise_std, "seed": self.seed}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "arch.json"), encoding="utf-8") as f:
            arch = json.load(f)
        pol = cls(**arch)
        pol.net.load_state_dict(torch.load(os.path.join(path, "weights.pt"), weights_only=True))
        return pol


@torch.no_grad()
def distributional_targets(online, target, support, reward, next_obs, next_mask, terminated, discount):
    """Distribution of reward + discount * Z_target(next, a*), projected back onto `support` (C51).

    a* is the online net's best LEGAL next action (Double DQN). Terminated rows,
    and rows with no legal next action, put all their mass on the reward.
    """
    n, atoms = len(reward), len(support)
    v_min, v_max = support[0].item(), support[-1].item()
    q_next = (online(next_obs).exp() * support).sum(-1)
    choose = masked_logits(q_next, next_mask).argmax(-1)
    p_next = target(next_obs).exp()[torch.arange(n), choose]
    look = discount * (1.0 - terminated) * next_mask.bool().any(-1)
    tz = (reward[:, None] + look[:, None] * support[None]).clamp(v_min, v_max)
    pos = (tz - v_min) / ((v_max - v_min) / (atoms - 1))
    lo, hi = pos.floor().long().clamp(0, atoms - 1), pos.ceil().long().clamp(0, atoms - 1)
    m = torch.zeros(n, atoms)
    # split each atom's mass between its two neighbours; when they coincide it all goes to lo
    m.scatter_add_(1, lo, p_next * (hi - pos + (lo == hi)))
    m.scatter_add_(1, hi, p_next * (pos - lo))
    return m


class RainbowLearner:
    def __init__(self, policy: RainbowPolicy, **cfg):
        self.policy = policy
        self.cfg = c = {**DEFAULTS, **cfg}
        self.buffer = PrioritizedReplayBuffer(c["buffer"], policy.obs_dim, policy.n_actions,
                                              alpha=c["alpha"], seed=c["seed"] + 1)
        self.target = copy.deepcopy(policy.net)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(policy.net.parameters(), lr=c["lr"], eps=c["adam_eps"])
        self.open = {}        # (game_id, seat) -> that seat's last moves, not yet n steps old
        self.moves = 0        # transitions received
        self.new = 0          # transitions since the last gradient step
        self.updates = 0      # gradient steps done

    def n_step(self, transitions):
        """Rows that each look up to n own moves ahead, with the discount for their look-ahead.

        A seat's row is ready once n more of its moves are in, or when its game ends
        for it; then its last rows are flushed with shorter look-aheads.
        """
        n, gamma = self.cfg["n_step"], self.cfg["gamma"]
        rows, disc = [], []

        def emit(q):
            last = q[-1]
            rows.append(replace(q[0], reward=sum(gamma ** k * t.reward for k, t in enumerate(q)),
                                next_obs=last.next_obs, next_mask=last.next_mask,
                                terminated=last.terminated, truncated=last.truncated))
            disc.append(gamma ** len(q))

        for t in transitions:
            key = (t.game_id, t.seat)
            q = self.open.setdefault(key, deque())
            q.append(t)
            if len(q) == n:
                emit(q)
                q.popleft()
            if t.terminated or t.truncated:
                while q:
                    emit(q)
                    q.popleft()
                del self.open[key]
        return rows, disc

    def add(self, transitions):
        rows, disc = self.n_step(transitions)
        self.buffer.add(rows, disc)
        self.moves += len(transitions)
        self.new += len(transitions)

    def ready(self):
        return len(self.buffer) >= max(self.cfg["warmup"], self.cfg["batch"]) and self.new >= self.cfg["learn_every"]

    def sync_target(self):
        self.target.load_state_dict(self.policy.net.state_dict())

    def beta(self):
        c = self.cfg
        return c["beta_start"] + (1.0 - c["beta_start"]) * min(self.moves / c["beta_moves"], 1.0)

    def update(self):
        """A learning round: one gradient step per `train_every` new transitions; the remainder carries over."""
        c, pol, net = self.cfg, self.policy, self.policy.net
        steps = self.new // c["train_every"]
        self.new -= steps * c["train_every"]
        net.set_noisy(True)
        losses, qs, skipped = [], [], 0
        for _ in range(steps):
            if self.updates % c["target_every"] == 0:  # also the first step: picks up run.init_from weights
                self.sync_target()
            b = self.buffer.sample(c["batch"], self.beta())
            net.reset_noise(pol.gen)
            self.target.reset_noise(pol.gen)
            m = distributional_targets(net, self.target, pol.support, b["reward"], b["next_obs"],
                                       b["next_mask"], b["terminated"], b["discount"])
            logp = net(b["obs"])[torch.arange(c["batch"]), b["action"]]
            per_row = -(m * logp).sum(-1)  # cross-entropy to the target distribution
            loss = (b["weight"] * per_row).mean()
            self.updates += 1
            if not torch.isfinite(loss):  # never let one bad batch poison the weights
                skipped += 1
                continue
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), c["max_grad_norm"])
            self.opt.step()
            self.buffer.update_priorities(b["index"], per_row.detach().numpy())
            losses.append(loss.item())
            qs.append((logp.detach().exp() * pol.support).sum(-1).mean().item())
        sigma = torch.cat([m.w_sigma.detach().abs().flatten() for m in net.noisy_layers()]).mean().item()
        out = {"loss": float(np.mean(losses)) if losses else float("nan"),
               "q_mean": float(np.mean(qs)) if qs else float("nan"),
               "noise_sigma": sigma, "beta": self.beta(), "buffer": len(self.buffer),
               "updates": self.updates}
        if skipped:
            out["skipped_steps"] = skipped
        return out
