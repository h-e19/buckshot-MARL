"""Shared contracts between the three lanes.

Every lane codes against these and nothing else of each other's. A change
here needs a pull request reviewed by both other lanes.

Vocabulary
    seat        "p0".."p3"; observations and action targets are relative to it
    transition  one learning example for one seat, from its move to its next move
    game_id     which parallel game a transition came from (runner-assigned)
"""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class Transition:
    """One seat's experience from one of its moves to its next move.

    The runner emits a seat's transitions in the order they happened, tagged
    with game_id and seat, so learners can rebuild per-seat sequences
    (PPO advantages, Rainbow multi-step returns).
    """
    obs: np.ndarray            # (obs_dim,) float32, as the seat saw it when acting
    mask: np.ndarray           # (n_actions,) int8, legal actions at that moment
    action: int
    reward: float              # everything this seat collected since this move
    next_obs: np.ndarray       # the seat's next own observation (or its last, if out)
    next_mask: np.ndarray      # all zeros when terminated
    terminated: bool           # this seat's game is over: died, or the game was won
    truncated: bool            # cut off by the move limit: bootstrap from next_obs
    game_id: int = -1
    seat: str = ""
    extras: dict = field(default_factory=dict)  # whatever act() returned for this row


@runtime_checkable
class Policy(Protocol):
    """Anything that picks moves: learning agents, frozen snapshots, bots."""
    name: str                  # unique within a run, e.g. "ppo-a", "heuristic"
    algo: str                  # registry key, e.g. "ppo", "dqn", "random"
    learning: bool             # False for frozen copies and bots

    def act(self, obs: np.ndarray, mask: np.ndarray,
            explore: bool = True) -> tuple[np.ndarray, list[dict]]:
        """Batched: obs (B, obs_dim), mask (B, n_actions) -> actions (B,), one extras dict per row.

        Must never return an action whose mask entry is 0. explore=False is
        used in evaluation (greedy / no exploration noise).
        """
        ...

    def save(self, path: str) -> None:
        """Write everything needed to rebuild this policy into the folder `path`."""
        ...

    @classmethod
    def load(cls, path: str) -> "Policy":
        """Rebuild a policy from a folder written by save()."""
        ...


@runtime_checkable
class Learner(Protocol):
    """Turns transitions into a better policy. One learner per learning policy."""
    policy: Policy

    def add(self, transitions: list[Transition]) -> None:
        """Receive this policy's transitions (frozen policies' are never sent)."""
        ...

    def ready(self) -> bool:
        """True when there is enough data to update (full PPO rollout, DQN warm-up done)."""
        ...

    def update(self) -> dict[str, float]:
        """Do one round of learning; return stats to log (losses, entropy, epsilon...)."""
        ...


def env_dims(env) -> tuple[int, int]:
    """(obs_dim, n_actions) read from the env. Never hard-code these: obs_dim changes."""
    agent = env.possible_agents[0]
    return (int(env.observation_space(agent)["observation"].shape[0]),
            int(env.action_space(agent).n))
