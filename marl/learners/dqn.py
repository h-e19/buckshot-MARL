"""Double DQN with action masking (Sprint 1, Person A; lane C builds NFSP on it).

Learning in one sentence: the network guesses, for every action, the final
reward of taking it now (its Q-value); after each move it nudges that guess
towards "reward + 0.99 x the best legal guess at my next own turn", using a
frozen copy of itself (the target network) for that second part.

Safeguards, all standard: a replay buffer (train on random old moves, not
back-to-back ones), a target network refreshed every `target_every` updates,
Double DQN (the online net picks the next action, the target net scores it),
Huber loss and gradient clipping.

Exploration is epsilon-greedy over legal actions: epsilon falls linearly from
eps_start to eps_end over the first eps_moves of the learner's moves. Frozen
copies (league snapshots, loaded checkpoints) play with eps_end, evaluation
(explore=False) is greedy. Every coin flip is seeded from run.seed.
"""
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from marl.checkpoint import register
from marl.policies.nets import masked_logits, mlp, silence_tag_inputs
from marl.replay import ReplayBuffer

DEFAULTS = dict(
    hidden=[256, 256],
    lr=1e-4,
    gamma=0.99,            # per own move, as for PPO
    buffer=200_000,        # transitions kept
    batch=256,
    warmup=20_000,         # transitions in the buffer before learning starts
    train_every=64,        # one gradient step per this many new transitions (~4 uses per transition)
    learn_every=4_096,     # transitions between learning rounds (64 steps each); also how often it logs
    target_every=2_000,    # gradient steps between target-network refreshes
    eps_start=1.0,
    eps_end=0.05,
    eps_moves=1_000_000,   # learner moves over which epsilon falls
    max_grad_norm=10.0,
    seed=0,
)


@register("dqn")
class DQNPolicy:
    learning = True

    def __init__(self, name, obs_dim, n_actions, hidden=(256, 256), frozen_epsilon=0.05, seed=0):
        self.name = name
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, list(hidden)
        self.frozen_epsilon = frozen_epsilon  # used whenever learning is False and explore is True
        self.epsilon = 1.0                    # set by the learner as training goes on
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.net = mlp([obs_dim, *self.hidden, n_actions], out_gain=0.1)
        silence_tag_inputs(self.net[0])

    def current_epsilon(self, explore=True):
        if not explore:
            return 0.0
        return self.epsilon if self.learning else self.frozen_epsilon

    @torch.no_grad()
    def act(self, obs, mask, explore=True):
        mask = np.asarray(mask).astype(bool)
        q = masked_logits(self.net(torch.as_tensor(obs, dtype=torch.float32)), torch.as_tensor(mask))
        best = q.argmax(-1).numpy()
        eps = self.current_epsilon(explore)
        if eps <= 0:
            return best, [{} for _ in best]
        # a random legal action per row: the largest of random scores on legal entries
        random_legal = np.where(mask, self.rng.random(mask.shape) + 1.0, 0.0).argmax(-1)
        a = np.where(self.rng.random(len(best)) < eps, random_legal, best)
        return a, [{} for _ in a]

    def save(self, path):
        torch.save(self.net.state_dict(), os.path.join(path, "weights.pt"))
        with open(os.path.join(path, "arch.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                       "hidden": self.hidden, "frozen_epsilon": self.frozen_epsilon, "seed": self.seed}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "arch.json"), encoding="utf-8") as f:
            arch = json.load(f)
        pol = cls(**arch)
        pol.net.load_state_dict(torch.load(os.path.join(path, "weights.pt"), weights_only=True))
        return pol


def epsilon_at(moves, eps_start, eps_end, eps_moves):
    """Linear fall from eps_start to eps_end over eps_moves, then flat."""
    frac = min(moves / eps_moves, 1.0) if eps_moves > 0 else 1.0
    return eps_start + frac * (eps_end - eps_start)


@torch.no_grad()
def double_dqn_targets(online, target, reward, next_obs, next_mask, terminated, gamma):
    """reward + gamma * Q_target(next, argmax over LEGAL actions of Q_online(next)).

    Terminated rows get no look-ahead. Truncated rows (move limit) keep it.
    A row with no legal next action looks ahead to 0, never to the -1e8 mask value.
    """
    choose = masked_logits(online(next_obs), next_mask).argmax(-1, keepdim=True)
    score = target(next_obs).gather(-1, choose).squeeze(-1)
    score = torch.where(next_mask.bool().any(-1), score, torch.zeros_like(score))
    return reward + gamma * (1.0 - terminated) * score


class DQNLearner:
    def __init__(self, policy: DQNPolicy, **cfg):
        self.policy = policy
        self.cfg = c = {**DEFAULTS, **cfg}
        self.buffer = ReplayBuffer(c["buffer"], policy.obs_dim, policy.n_actions, seed=c["seed"] + 1)
        self.target = copy.deepcopy(policy.net)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(policy.net.parameters(), lr=c["lr"])
        self.moves = 0        # transitions received
        self.new = 0          # transitions since the last gradient step
        self.updates = 0      # gradient steps done
        self.policy.epsilon = c["eps_start"]

    def add(self, transitions):
        self.buffer.add(transitions)
        self.moves += len(transitions)
        self.new += len(transitions)
        c = self.cfg
        self.policy.epsilon = epsilon_at(self.moves, c["eps_start"], c["eps_end"], c["eps_moves"])

    def ready(self):
        return len(self.buffer) >= max(self.cfg["warmup"], self.cfg["batch"]) and self.new >= self.cfg["learn_every"]

    def sync_target(self):
        self.target.load_state_dict(self.policy.net.state_dict())

    def update(self):
        """A learning round: one gradient step per `train_every` new transitions; the remainder carries over."""
        c, net = self.cfg, self.policy.net
        steps = self.new // c["train_every"]
        self.new -= steps * c["train_every"]
        losses, qs, skipped = [], [], 0
        for _ in range(steps):
            if self.updates % c["target_every"] == 0:  # also the first step: picks up run.init_from weights
                self.sync_target()
            b = self.buffer.sample(c["batch"])
            y = double_dqn_targets(net, self.target, b["reward"], b["next_obs"], b["next_mask"],
                                   b["terminated"], c["gamma"])
            q = net(b["obs"]).gather(-1, b["action"].unsqueeze(-1)).squeeze(-1)
            loss = F.smooth_l1_loss(q, y)
            self.updates += 1
            if not torch.isfinite(loss):  # never let one bad batch poison the weights
                skipped += 1
                continue
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), c["max_grad_norm"])
            self.opt.step()
            losses.append(loss.item())
            qs.append(q.mean().item())
        out = {"loss": float(np.mean(losses)) if losses else float("nan"),
               "q_mean": float(np.mean(qs)) if qs else float("nan"),
               "epsilon": float(self.policy.epsilon), "buffer": len(self.buffer),
               "updates": self.updates}
        if skipped:
            out["skipped_steps"] = skipped
        return out
