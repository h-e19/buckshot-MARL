"""Checkpoint format shared by all lanes.

A checkpoint is one folder:

    <store>/<run>/<policy name>-<moves>/
        meta.json       algo, name, moves trained, obs_dim, n_actions, env version, config, created
        ...             whatever the policy's save() writes (e.g. weights.pt)

Any laptop can rebuild any agent from the folder alone: load_checkpoint reads
meta.json, looks the algo up in REGISTRY and calls that class's load().
Policy classes register themselves with @register("algo-name").
"""
import json
import os
from datetime import datetime

from marl.types import Policy

REGISTRY: dict[str, type] = {}
META = "meta.json"


def register(algo: str):
    """Class decorator: make a Policy class loadable by its algo name."""
    def wrap(cls):
        if algo in REGISTRY and REGISTRY[algo] is not cls:
            raise ValueError(f"algo name {algo!r} already registered to {REGISTRY[algo].__name__}")
        REGISTRY[algo] = cls
        cls.algo = algo
        return cls
    return wrap


def save_checkpoint(policy: Policy, store: str, run: str, moves: int,
                    obs_dim: int, n_actions: int, config: dict | None = None,
                    env_version: str = "buckshot_mp_v2") -> str:
    """Save `policy` into a new checkpoint folder and return its path."""
    path = os.path.join(store, run, f"{policy.name}-{moves}")
    os.makedirs(path, exist_ok=False)
    policy.save(path)
    meta = {
        "algo": policy.algo, "name": policy.name, "moves": int(moves),
        "obs_dim": int(obs_dim), "n_actions": int(n_actions),
        "env_version": env_version, "config": config or {},
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with open(os.path.join(path, META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def read_meta(path: str) -> dict:
    with open(os.path.join(path, META), encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint(path: str, obs_dim: int | None = None, n_actions: int | None = None) -> Policy:
    """Rebuild a policy from a checkpoint folder.

    Pass the current env's obs_dim / n_actions to fail loudly on a mismatch
    (e.g. a snapshot from before the recent-events block was added).
    """
    meta = read_meta(path)
    for key, want in (("obs_dim", obs_dim), ("n_actions", n_actions)):
        if want is not None and meta[key] != want:
            raise ValueError(f"{path}: checkpoint has {key}={meta[key]}, env has {want}")
    if meta["algo"] not in REGISTRY:
        raise KeyError(f"no policy class registered for algo {meta['algo']!r}; import its module first")
    policy = REGISTRY[meta["algo"]].load(path)
    policy.learning = False  # loaded snapshots play frozen unless a learner takes them over
    return policy
