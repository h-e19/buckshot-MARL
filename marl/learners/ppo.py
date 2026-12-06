"""PPO with action masking (lane B).

Learning in one sentence: play a rollout with the current network, then
nudge it towards moves that turned out better than the value head expected
(positive advantage) and away from worse ones, never moving too far at once
(the clip).

Advantages use GAE over each seat's own sequence of moves (game_id, seat),
because a seat's "next state" is its next own turn, not the next env step.
"""
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.distributions import Categorical

from marl.checkpoint import register
from marl.policies.nets import ActorCritic
from marl.types import Transition

DEFAULTS = dict(
    hidden=[256, 256],
    lr=3e-4,
    gamma=0.99,          # how much a reward 1 move later counts (per own move)
    gae_lambda=0.95,
    clip=0.2,
    epochs=4,
    minibatch=1024,
    rollout=8192,        # transitions per update
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
)


@register("ppo")
class PPOPolicy:
    learning = True

    def __init__(self, name, obs_dim, n_actions, hidden=(256, 256)):
        self.name = name
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, list(hidden)
        self.net = ActorCritic(obs_dim, n_actions, hidden)

    @torch.no_grad()
    def act(self, obs, mask, explore=True):
        logits, value = self.net(torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(mask))
        dist = Categorical(logits=logits)
        a = dist.sample() if explore else logits.argmax(-1)
        logp = dist.log_prob(a).numpy()
        value = value.numpy()
        return a.numpy(), [{"logp": float(lp), "value": float(v)} for lp, v in zip(logp, value)]

    def save(self, path):
        torch.save(self.net.state_dict(), os.path.join(path, "weights.pt"))
        with open(os.path.join(path, "arch.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                       "hidden": self.hidden}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "arch.json"), encoding="utf-8") as f:
            arch = json.load(f)
        pol = cls(**arch)
        pol.net.load_state_dict(torch.load(os.path.join(path, "weights.pt"), weights_only=True))
        return pol


def gae(rewards, v, v_next, terminated, chain_end, gamma, lam):
    """Advantages, computed backwards along each chain.

    Arrays are ordered so each chain (one seat in one game) is contiguous and
    in play order. chain_end[i] is True for a chain's last transition in this
    batch (terminated, truncated, or cut by the rollout boundary); there the
    advantage is just the one-step TD error, bootstrapped by v_next unless
    terminated.
    """
    delta = rewards + gamma * v_next * (1.0 - terminated) - v
    adv = np.zeros_like(delta)
    run = 0.0
    for i in range(len(delta) - 1, -1, -1):
        run = delta[i] + (0.0 if chain_end[i] else gamma * lam * run)
        adv[i] = run
    return adv


class PPOLearner:
    def __init__(self, policy: PPOPolicy, **cfg):
        self.policy = policy
        self.cfg = {**DEFAULTS, **cfg}
        self.opt = torch.optim.Adam(policy.net.parameters(), lr=self.cfg["lr"], eps=1e-5)
        self.buf: list[Transition] = []

    def add(self, transitions):
        self.buf.extend(transitions)

    def ready(self):
        return len(self.buf) >= self.cfg["rollout"]

    def _arrays(self):
        chains = defaultdict(list)  # keep each seat's moves together and in order
        for t in self.buf:
            chains[(t.game_id, t.seat)].append(t)
        ts, ends = [], []
        for chain in chains.values():
            ts.extend(chain)
            ends.extend([False] * (len(chain) - 1) + [True])
        f32 = lambda xs: torch.as_tensor(np.array(xs, dtype=np.float32))
        return dict(
            obs=f32([t.obs for t in ts]), next_obs=f32([t.next_obs for t in ts]),
            mask=torch.as_tensor(np.array([t.mask for t in ts])),
            act=torch.as_tensor([t.action for t in ts]),
            rew=np.array([t.reward for t in ts], np.float32),
            term=np.array([t.terminated for t in ts], np.float32),
            end=np.array(ends) | np.array([t.terminated or t.truncated for t in ts]),
            logp=f32([t.extras["logp"] for t in ts]),
        )

    def update(self):
        c = self.cfg
        d = self._arrays()
        net = self.policy.net
        with torch.no_grad():
            v = net.value(d["obs"]).numpy()
            v_next = net.value(d["next_obs"]).numpy()
        adv = gae(d["rew"], v, v_next, d["term"], d["end"], c["gamma"], c["gae_lambda"])
        ret = torch.as_tensor(adv + v)
        # normalise over the whole batch: a leftover minibatch of one row has no std (NaN)
        adv = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))

        n = len(adv)
        stats = defaultdict(list)
        for _ in range(c["epochs"]):
            for idx in torch.randperm(n).split(c["minibatch"]):
                logits, value = net(d["obs"][idx], d["mask"][idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(d["act"][idx])
                ratio = (logp - d["logp"][idx]).exp()
                a = adv[idx]
                pg =-torch.min(ratio * a, ratio.clamp(1 - c["clip"], 1 + c["clip"]) * a).mean()
                vf = 0.5 * (value - ret[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pg + c["vf_coef"] * vf - c["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), c["max_grad_norm"])
                self.opt.step()
                with torch.no_grad():
                    stats["policy_loss"].append(pg.item())
                    stats["value_loss"].append(vf.item())
                    stats["entropy"].append(ent.item())
                    stats["approx_kl"].append(((ratio - 1) - ratio.log()).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > c["clip"]).float().mean().item())
        self.buf = []
        out = {k: float(np.mean(x)) for k, x in stats.items()}
        out["explained_var"] = float(1 - np.var(ret.numpy() - v) / (np.var(ret.numpy()) + 1e-8))
        out["batch"] = n
        return out
