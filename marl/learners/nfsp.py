"""NFSP on top of DQN (lane C).

Neural Fictitious Self-Play keeps two networks:

    .net      the ordinary Double-DQN best-response network (inherited)
    .avg_net  a classifier trained on the best-response actions it actually chose

Each training move samples a mode with probability `eta`: best response
(epsilon-greedy DQN) or average policy (masked softmax).  A reservoir buffer
keeps a uniform sample of (observation, mask, greedy best-response action)
rows, so the average policy learns the whole run, not only recent games.
Evaluation and frozen snapshots always play the average policy.

The reservoir stores the greedy action, not the epsilon-greedy one: epsilon
starts at 1.0, so storing the executed action would fill the start of training
with random moves.
"""
import json
import os
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from marl.checkpoint import register
from marl.learners.dqn import DEFAULTS as DQN_DEFAULTS, DQNLearner, DQNPolicy
from marl.policies.nets import masked_logits, mlp, silence_tag_inputs
from marl.replay import ReservoirBuffer

DEFAULTS = {
    **DQN_DEFAULTS,
    "eta": 0.1,              # probability of playing the best response, per move
    "eval_mode": "sample",   # "sample" or "argmax" for the average policy at eval
    "reservoir": 1_000_000,  # rows kept for average-policy training
    "avg_batch": 256,
    "avg_lr": 1e-4,
    "avg_warmup": 2_000,     # reservoir rows before the average net starts learning
    "avg_max_grad_norm": 10.0,
}


@register("nfsp")
class NFSPPolicy(DQNPolicy):
    """Best-response DQN plus an average-policy network.

    Inherits .net (the Q-network), .epsilon and DQNPolicy.act.  `.net` stays the
    DQN checkpoint's Q-network, so `run.init_from` and the target-net pickup on
    the first update work unchanged.
    """

    learning = True

    def __init__(self, name, obs_dim, n_actions, hidden=(256, 256),
                 frozen_epsilon=0.05, seed=0, eta=0.1, eval_mode="sample"):
        super().__init__(name, obs_dim, n_actions, hidden, frozen_epsilon, seed)
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        if eval_mode not in ("sample", "argmax"):
            raise ValueError(f"eval_mode must be 'sample' or 'argmax', got {eval_mode!r}")
        self.eta = float(eta)
        self.eval_mode = eval_mode
        self.avg_net = mlp([obs_dim, *self.hidden, n_actions], out_gain=0.1)
        silence_tag_inputs(self.avg_net[0])

    @torch.no_grad()
    def act(self, obs, mask, explore=True):
        obs = np.asarray(obs)
        mask = np.asarray(mask).astype(bool)
        b = len(obs)
        actions = np.empty(b, dtype=np.int64)
        extras = [{"br": False} for _ in range(b)]

        # Best response is only used while training. Frozen snapshots and
        # evaluation play the average policy.
        use_br = np.zeros(b, dtype=bool)
        if self.learning and explore:
            use_br = self.rng.random(b) < self.eta

        if use_br.any():
            br_obs, br_mask = obs[use_br], mask[use_br]
            # explore=False -> current_epsilon() == 0 -> greedy a*, no RNG draws.
            br_best, _ = super().act(br_obs, br_mask, explore=False)
            # explore=True -> the normal epsilon-greedy action; RNG draws are
            # exactly those of a single DQN act() call.
            br_actual, _ = super().act(br_obs, br_mask, explore=True)
            actions[use_br] = br_actual
            for i, a in zip(np.flatnonzero(use_br), br_best):
                extras[int(i)] = {"br": True, "br_action": int(a)}

        avg_rows = ~use_br
        if avg_rows.any():
            logits = masked_logits(
                self.avg_net(torch.as_tensor(obs[avg_rows], dtype=torch.float32)),
                torch.as_tensor(mask[avg_rows]),
            )
            if not explore and self.eval_mode == "argmax":
                a = logits.argmax(-1).numpy()
            else:
                probs = torch.softmax(logits, dim=-1).numpy()
                a = np.array([self.rng.choice(self.n_actions, p=p) for p in probs], dtype=np.int64)
            actions[avg_rows] = a

        return actions, extras

    def save(self, path):
        torch.save(self.net.state_dict(), os.path.join(path, "weights.pt"))
        torch.save(self.avg_net.state_dict(), os.path.join(path, "avg.pt"))
        with open(os.path.join(path, "arch.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                       "hidden": self.hidden, "frozen_epsilon": self.frozen_epsilon,
                       "seed": self.seed, "eta": self.eta, "eval_mode": self.eval_mode}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "arch.json"), encoding="utf-8") as f:
            arch = json.load(f)
        pol = cls(**arch)
        pol.net.load_state_dict(torch.load(os.path.join(path, "weights.pt"), weights_only=True))
        pol.avg_net.load_state_dict(torch.load(os.path.join(path, "avg.pt"), weights_only=True))
        return pol


class NFSPLearner:
    """One DQN learning round plus the same number of average-policy steps."""

    def __init__(self, policy: NFSPPolicy, **cfg):
        self.policy = policy
        self.cfg = c = {**DEFAULTS, **cfg}
        self.br = DQNLearner(policy, **cfg)
        self.reservoir = ReservoirBuffer(c["reservoir"], policy.obs_dim, policy.n_actions,
                                         seed=c["seed"] + 2)
        self.avg_opt = torch.optim.Adam(policy.avg_net.parameters(), lr=c["avg_lr"])
        self.avg_updates = 0

    @property
    def moves(self):
        return self.br.moves

    def add(self, transitions):
        self.br.add(transitions)
        # Only best-response moves teach the average policy, and they teach it the
        # greedy action a*, not the epsilon-greedy move actually played.
        br = [replace(t, action=int(t.extras.get("br_action", t.action)))
              for t in transitions if t.extras.get("br")]
        if br:
            self.reservoir.add(br)

    def ready(self):
        # One clock, DQN's: comparable logs and the same learning-round cadence.
        return self.br.ready()

    def update(self):
        c = self.cfg
        before = self.br.updates
        stats = {f"rl/{k}": v for k, v in self.br.update().items()}
        br_steps = self.br.updates - before

        if br_steps and len(self.reservoir) >= max(c["avg_warmup"], c["avg_batch"]):
            net = self.policy.avg_net
            losses, accs, ents, skipped = [], [], [], 0
            for _ in range(br_steps):
                b = self.reservoir.sample(c["avg_batch"])
                logits = masked_logits(net(b["obs"]), b["mask"])
                loss = F.cross_entropy(logits, b["action"])
                if not torch.isfinite(loss):  # never let one bad batch poison the weights
                    skipped += 1
                    continue
                self.avg_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), c["avg_max_grad_norm"])
                self.avg_opt.step()
                self.avg_updates += 1
                with torch.no_grad():
                    losses.append(loss.item())
                    accs.append((logits.argmax(-1) == b["action"]).float().mean().item())
                    ents.append(Categorical(logits=logits).entropy().mean().item())
            if losses:
                stats.update({
                    "sl/loss": float(np.mean(losses)),
                    "sl/acc": float(np.mean(accs)),
                    "sl/entropy": float(np.mean(ents)),
                    "sl/steps": len(losses),
                })
            if skipped:
                stats["sl/skipped_steps"] = skipped

        stats["sl/reservoir"] = len(self.reservoir)
        stats["sl/updates"] = self.avg_updates
        return stats
