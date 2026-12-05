"""Non-learning policies. Lane A owns this file and adds the heuristic bot in Sprint 1.

RandomPolicy is here from day 0 as the reference implementation of the
Policy contract and as the first baseline opponent.
"""
import json
import os

import numpy as np

from marl.checkpoint import register


@register("random")
class RandomPolicy:
    """Picks uniformly among legal actions."""
    learning = False

    def __init__(self, name: str = "random", seed: int | None = None):
        self.name = name
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask, explore=True):
        mask = np.asarray(mask)
        actions = np.empty(len(mask), dtype=np.int64)
        for i, row in enumerate(mask):
            legal = np.flatnonzero(row)
            actions[i] = self.rng.choice(legal)
        return actions, [{} for _ in range(len(mask))]

    def save(self, path):
        with open(os.path.join(path, "random.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "seed": self.seed}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "random.json"), encoding="utf-8") as f:
            return cls(**json.load(f))
