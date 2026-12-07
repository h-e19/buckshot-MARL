"""League: the checkpoint pool and the seating sampler (lane A).

    league = League([ppo], bots=[HeuristicPolicy()], latest=0.5, past=0.4, bot=0.1)
    league.seat(["p0", "p1", "p2", "p3"])   # -> {seat: Policy}, one call per new game
    league.snapshot(moves)                  # every so often: freeze a copy of each learner

Each seat is filled on its own: the latest learning policy with probability
`latest`, a random frozen snapshot with `past`, a bot with `bot`. The latest
learner gives the training data; snapshots guard against going in circles and
forgetting; the bot is a fixed, sane style it must keep beating
(docs/training_plan.html, Part 9.1). A share with nothing to pick from (no
snapshots yet, no bots) goes to the latest learner, so an empty league is plain
self-play. Every game gets at least one learning seat, else it teaches nothing.

The pool keeps the newest `max_snapshots`, so sampling favours recent ones.
Snapshots are copied through the policy's own save()/load(), so any registered
algo works, and are named "<learner>@<moves>" to stay unique within a run.
"""
import tempfile
from collections import Counter

import numpy as np

from marl.checkpoint import load_checkpoint
from marl.types import Policy


def freeze(policy: Policy, name: str) -> Policy:
    """A frozen copy of `policy` under a new name, made with its own save()/load()."""
    with tempfile.TemporaryDirectory() as tmp:
        policy.save(tmp)
        copy = type(policy).load(tmp)
    copy.name = name
    copy.learning = False
    return copy


class League:
    def __init__(self, learners, bots=(), latest=0.5, past=0.4, bot=0.1, max_snapshots=20, seed=0):
        if not learners:
            raise ValueError("a league needs at least one learning policy")
        if min(latest, past, bot) < 0 or latest + past + bot <= 0:
            raise ValueError(f"shares must be >= 0 with a positive sum, got {latest}, {past}, {bot}")
        self.learners = list(learners)
        self.bots = list(bots)
        self.shares = {"latest": latest, "past": past, "bot": bot}
        self.max_snapshots = max_snapshots
        self.pool: list[Policy] = []
        self.rng = np.random.default_rng(seed)
        self.counts = Counter()  # seats filled per kind since the last stats()
        # Chance of each learner when a seat goes to "latest" (None = uniform). Co-training
        # (marl/cotrain.py) sets it every game to even out move budgets; 0 benches a learner.
        self.learner_weights = None

    @classmethod
    def from_config(cls, cfg: dict, learners, seed=0):
        """Build from a config's [league] table; a missing table means self-play with no bots."""
        from marl.policies.bots import (BullyPolicy, HeuristicPlusPolicy, HeuristicPolicy, KingslayerPolicy,
                                        RandomPolicy, SurvivorPolicy, TitForTatPolicy)
        makers = {"heuristic": HeuristicPolicy, "heuristic_plus": HeuristicPlusPolicy,
                  "tit_for_tat": TitForTatPolicy, "bully": BullyPolicy, "kingslayer": KingslayerPolicy,
                  "survivor": SurvivorPolicy,
                  "random": lambda: RandomPolicy(seed=seed)}
        bots = [makers[b]() for b in cfg.get("bots", ["heuristic"])]
        league = cls(learners, bots, latest=cfg.get("latest", 1.0), past=cfg.get("past", 0.0),
                     bot=cfg.get("bot", 0.0), max_snapshots=cfg.get("max_snapshots", 20), seed=seed)
        for path in cfg.get("checkpoints", []):  # e.g. snapshots from another laptop
            league.add(load_checkpoint(path))
        return league

    # ------------------------------------------------------------------- pool
    def add(self, policy: Policy) -> None:
        """Put a frozen policy in the pool, dropping the oldest past max_snapshots."""
        if any(p.name == policy.name for p in self.pool + self.learners + self.bots):
            raise ValueError(f"name {policy.name!r} is already in the league")
        policy.learning = False
        self.pool.append(policy)
        del self.pool[:-self.max_snapshots]

    def snapshot(self, moves: int) -> list[Policy]:
        """Freeze a copy of every learner into the pool, named "<learner>@<moves>"."""
        snaps = [freeze(p, f"{p.name}@{moves}") for p in self.learners]
        for s in snaps:
            self.add(s)
        return snaps

    # ---------------------------------------------------------------- seating
    def seat(self, seats) -> dict:
        """One game's seating: {seat: Policy}, with at least one learning seat."""
        kinds = ["latest", "past", "bot"]
        w = np.array([self.shares["latest"],
                      self.shares["past"] if self.pool else 0.0,
                      self.shares["bot"] if self.bots else 0.0])
        if w[0] == 0 and w.sum() == 0:
            w[0] = 1.0
        picks = [kinds[i] for i in self.rng.choice(3, size=len(seats), p=w / w.sum())]
        if "latest" not in picks:
            picks[self.rng.integers(len(picks))] = "latest"
        self.counts.update(picks)
        source = {"latest": self.learners, "past": self.pool, "bot": self.bots}
        w = self.learner_weights
        if w is not None:
            w = np.asarray(w, dtype=float)
            if len(w) != len(self.learners) or w.min() < 0 or w.sum() <= 0:
                raise ValueError(f"learner_weights must be {len(self.learners)} non-negative numbers, got {w}")
            w = w / w.sum()

        def pick(k):
            if k == "latest" and w is not None:
                return self.learners[self.rng.choice(len(self.learners), p=w)]
            return source[k][self.rng.integers(len(source[k]))]
        return {s: pick(k) for s, k in zip(seats, picks)}

    def stats(self) -> dict[str, float]:
        """Share of seats filled by each kind since the last call, and the pool size, for the training log."""
        total = max(sum(self.counts.values()), 1)
        out = {**{f"league/{k}_share": self.counts[k] / total for k in ("latest", "past", "bot")},
               "league/pool_size": len(self.pool)}
        self.counts.clear()
        return out
