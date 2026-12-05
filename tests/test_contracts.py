"""Shared-contract tests. Any change to marl/types.py or marl/checkpoint.py must keep these green."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from marl.checkpoint import REGISTRY, load_checkpoint, read_meta, register, save_checkpoint  # noqa: E402
from marl.policies.bots import RandomPolicy  # noqa: E402
from marl.types import Policy, Transition, env_dims  # noqa: E402


def test_env_dims_read_from_env():
    assert env_dims(B.BuckshotMPEnv(n_players=4)) == (109, 44)
    assert env_dims(B.BuckshotMPEnv(n_players=2)) == (109, 44)


def test_random_policy_is_a_policy():
    assert isinstance(RandomPolicy(), Policy)
    assert REGISTRY["random"] is RandomPolicy


def test_random_policy_plays_legal_batched_moves():
    env = B.BuckshotMPEnv(n_players=4)
    pol = RandomPolicy(seed=0)
    for seed in range(20):
        env.reset(seed=seed)
        for agent in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            if term or trunc:
                env.step(None)
                continue
            actions, extras = pol.act(obs["observation"][None], obs["action_mask"][None])
            assert actions.shape == (1,) and len(extras) == 1
            assert obs["action_mask"][actions[0]] == 1
            env.step(int(actions[0]))


def test_checkpoint_roundtrip(tmp_path):
    pol = RandomPolicy(name="rnd-a", seed=5)
    path = save_checkpoint(pol, str(tmp_path), "run1", moves=1000, obs_dim=65, n_actions=44,
                           config={"lr": 3e-4})
    meta = read_meta(path)
    assert meta["algo"] == "random" and meta["moves"] == 1000 and meta["config"] == {"lr": 3e-4}
    back = load_checkpoint(path, obs_dim=65, n_actions=44)
    assert isinstance(back, RandomPolicy) and back.name == "rnd-a" and back.learning is False


def test_checkpoint_refuses_wrong_sizes(tmp_path):
    path = save_checkpoint(RandomPolicy(), str(tmp_path), "run1", moves=1, obs_dim=65, n_actions=44)
    with pytest.raises(ValueError):
        load_checkpoint(path, obs_dim=106)


def test_register_refuses_duplicate_names():
    with pytest.raises(ValueError):
        @register("random")
        class Other:
            pass


def test_transition_defaults():
    z = np.zeros(65, np.float32)
    m = np.zeros(44, np.int8)
    t = Transition(z, m, 0, 0.0, z, m, False, False)
    assert t.game_id == -1 and t.seat == "" and t.extras == {}
    assert Transition(z, m, 0, 0.0, z, m, False, False).extras is not t.extras


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
