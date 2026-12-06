"""PPO tests: legal moves, checkpoint roundtrip, advantage maths, one update end to end."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marl.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from marl.learners.ppo import PPOLearner, PPOPolicy, gae  # noqa: E402
from marl.runner import Runner  # noqa: E402
from marl.types import Policy, env_dims  # noqa: E402
import buckshot_env as B  # noqa: E402


def test_policy_contract_and_legal_moves():
    pol = PPOPolicy("ppo-t", 65, 44)
    assert isinstance(pol, Policy)
    mask = np.zeros((200, 44), np.int8)
    rng = np.random.default_rng(0)
    for row in mask:
        row[rng.choice(44, size=3, replace=False)] = 1
    obs = rng.normal(size=(200, 65)).astype(np.float32)
    for explore in (True, False):
        a, ex = pol.act(obs, mask, explore=explore)
        assert mask[np.arange(200), a].all()
        assert len(ex) == 200 and {"logp", "value"} <= ex[0].keys()


def test_checkpoint_roundtrip_same_outputs(tmp_path):
    pol = PPOPolicy("ppo-t", 65, 44, hidden=[32, 32])
    path = save_checkpoint(pol, str(tmp_path), "r", 10, 65, 44)
    back = load_checkpoint(path, obs_dim=65, n_actions=44)
    x = torch.randn(5, 65)
    m = torch.ones(5, 44, dtype=torch.int8)
    assert torch.allclose(pol.net(x, m)[0], back.net(x, m)[0])
    assert back.learning is False


def test_gae_by_hand():
    # one chain of 3 moves, ends with +1 when terminated; gamma=1, lambda=1 -> advantage = 1 - v
    v = np.array([0.2, 0.5, 0.9], np.float32)
    v_next = np.array([0.5, 0.9, 0.0], np.float32)
    adv = gae(np.array([0, 0, 1], np.float32), v, v_next, np.array([0, 0, 1], np.float32),
              np.array([False, False, True]), gamma=1.0, lam=1.0)
    assert np.allclose(adv, 1 - v)
    # a chain cut by the rollout boundary bootstraps from v_next instead of reading past it
    adv = gae(np.zeros(2, np.float32), np.array([0.1, 0.1], np.float32), np.array([0.3, 0.7], np.float32),
              np.zeros(2, np.float32), np.array([True, True]), gamma=1.0, lam=1.0)
    assert np.allclose(adv, [0.2, 0.6])


def test_one_update_end_to_end():
    torch.manual_seed(0)
    pol = PPOPolicy("ppo-t", *env_dims(B.BuckshotMPEnv()), hidden=[64, 64])
    learner = PPOLearner(pol, rollout=1024, minibatch=256, epochs=2)
    runner = Runner([pol], n_games=16, seed=0)
    while not learner.ready():
        learner.add(runner.step().get("ppo-t", []))
    stats = learner.update()
    assert np.isfinite(list(stats.values())).all()
    assert learner.buf == []


def test_update_with_one_row_left_over():
    """A batch one longer than a multiple of the minibatch leaves a single-row minibatch."""
    torch.manual_seed(0)
    pol = PPOPolicy("ppo-t", *env_dims(B.BuckshotMPEnv()), hidden=[16, 16])
    learner = PPOLearner(pol, rollout=257, minibatch=256, epochs=2)
    runner = Runner([pol], n_games=8, seed=0)
    while not learner.ready():
        learner.add(runner.step().get("ppo-t", []))
    learner.buf = learner.buf[:257]
    stats = learner.update()
    assert np.isfinite(list(stats.values())).all()
    assert all(torch.isfinite(p).all() for p in pol.net.parameters())
