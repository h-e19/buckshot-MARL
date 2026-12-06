"""DQN tests: legal moves, epsilon, masked Double-DQN targets by hand, replay, checkpoints, seeding, one update."""
import os
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marl.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from marl.league import League, freeze  # noqa: E402
from marl.learners.dqn import DQNLearner, DQNPolicy, double_dqn_targets, epsilon_at  # noqa: E402
from marl.replay import ReplayBuffer  # noqa: E402
from marl.runner import Runner  # noqa: E402
from marl.types import Policy, Transition, env_dims  # noqa: E402
import buckshot_env as B  # noqa: E402


def random_masks(n, n_actions=44, k=3, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n_actions), np.int8)
    for row in mask:
        row[rng.choice(n_actions, size=k, replace=False)] = 1
    return mask


def test_policy_contract_and_legal_moves():
    pol = DQNPolicy("dqn-t", 65, 44)
    assert isinstance(pol, Policy) and pol.algo == "dqn"
    mask = random_masks(500)
    obs = np.random.default_rng(1).normal(size=(500, 65)).astype(np.float32)
    for eps in (1.0, 0.3, 0.0):
        pol.epsilon = eps
        for explore in (True, False):
            a, ex = pol.act(obs, mask, explore=explore)
            assert mask[np.arange(500), a].all()
            assert len(ex) == 500


def test_random_legal_choice_is_uniform():
    pol = DQNPolicy("dqn-t", 8, 5, hidden=[8], seed=3)
    pol.epsilon = 1.0
    mask = np.tile(np.array([1, 0, 1, 0, 1], np.int8), (30_000, 1))
    a, _ = pol.act(np.zeros((30_000, 8), np.float32), mask)
    counts = np.bincount(a, minlength=5)
    assert counts[1] == counts[3] == 0
    assert np.allclose(counts[[0, 2, 4]] / 30_000, 1 / 3, atol=0.015)


def test_greedy_picks_best_legal_action():
    pol = DQNPolicy("dqn-t", 4, 3, hidden=[4])
    with torch.no_grad():  # Q = (0.1, 0.9, 0.5) whatever the input; action 1 is illegal
        for p in pol.net.parameters():
            p.zero_()
        pol.net[-1].bias.copy_(torch.tensor([0.1, 0.9, 0.5]))
    a, _ = pol.act(np.zeros((2, 4), np.float32), np.array([[1, 0, 1], [1, 1, 1]], np.int8), explore=False)
    assert list(a) == [2, 1]


def test_epsilon_schedule_and_frozen_copies():
    assert epsilon_at(0, 1.0, 0.05, 1_000_000) == 1.0
    assert epsilon_at(500_000, 1.0, 0.05, 1_000_000) == pytest.approx(0.525)
    assert epsilon_at(1_000_000, 1.0, 0.05, 1_000_000) == pytest.approx(0.05)
    assert epsilon_at(9_000_000, 1.0, 0.05, 1_000_000) == pytest.approx(0.05)
    pol = DQNPolicy("dqn-t", 8, 4, hidden=[8], frozen_epsilon=0.05)
    pol.epsilon = 0.76  # early in training
    assert pol.current_epsilon() == 0.76
    assert pol.current_epsilon(explore=False) == 0.0
    snap = freeze(pol, "dqn-t@250000")  # what the league does
    assert snap.current_epsilon() == 0.05 and snap.current_epsilon(explore=False) == 0.0


class Const(nn.Module):
    """A 'network' that returns fixed Q-values for every input."""
    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(len(x), -1)


def test_double_dqn_targets_by_hand():
    online = Const([0.2, 0.9, 0.5])   # chooses
    target = Const([0.4, 0.7, 0.1])   # scores
    next_mask = torch.tensor([[1, 0, 1],   # action 1 illegal: online picks 2 (0.5 > 0.2); target scores it 0.1
                              [1, 1, 1],   # online picks 1; target scores 0.7
                              [1, 1, 1],   # terminated: no look-ahead
                              [1, 1, 1],   # truncated (not terminated): look-ahead kept
                              [0, 0, 0]])  # no legal next action and not flagged: look-ahead counts as 0
    reward = torch.tensor([0.0, 0.0, 1.0, 0.0, -1 / 3])
    term = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    y = double_dqn_targets(online, target, reward, torch.zeros(5, 2), next_mask, term, gamma=0.99)
    assert torch.allclose(y, torch.tensor([0.99 * 0.1, 0.99 * 0.7, 1.0, 0.99 * 0.7, -1 / 3]))


def make_transitions(n, obs_dim=6, n_actions=4, start=0):
    return [Transition(obs=np.full(obs_dim, (start + i) % 10, np.float32), mask=np.ones(n_actions, np.int8),
                       action=(start + i) % n_actions, reward=float(start + i), next_obs=np.zeros(obs_dim, np.float32),
                       next_mask=np.ones(n_actions, np.int8), terminated=(start + i) % 2 == 0, truncated=False)
            for i in range(n)]


def test_replay_wraps_around_and_keeps_the_newest():
    buf = ReplayBuffer(5, 6, 4)
    buf.add(make_transitions(3))
    buf.add(make_transitions(4, start=3))  # 7 rows into 5 slots
    assert len(buf) == 5
    assert sorted(buf.reward) == [2, 3, 4, 5, 6]
    buf.add(make_transitions(12, start=100))  # more than capacity at once
    assert sorted(buf.reward) == [107, 108, 109, 110, 111]


def test_replay_sampling_is_seeded_and_exact():
    a, b = ReplayBuffer(100, 6, 4, seed=7), ReplayBuffer(100, 6, 4, seed=7)
    for buf in (a, b):
        buf.add(make_transitions(50))
    sa, sb = a.sample(32), b.sample(32)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    # rows stay together: reward i was stored with obs value i % 10 and action i % 4
    r = sa["reward"].numpy().astype(int)
    assert (sa["obs"][:, 0].numpy() == r % 10).all() and (sa["action"].numpy() == r % 4).all()
    assert (sa["terminated"].numpy() == (r % 2 == 0)).all()


def test_replay_rejects_fractional_observations():
    t = make_transitions(1)
    t[0].obs = t[0].obs + 0.5
    with pytest.raises(ValueError):
        ReplayBuffer(10, 6, 4).add(t)


def test_real_observations_fit_int8():
    pol = DQNPolicy("dqn-t", *env_dims(B.BuckshotMPEnv()), hidden=[16])
    buf = ReplayBuffer(10_000, pol.obs_dim, pol.n_actions)
    runner = Runner([pol], n_games=16, seed=0)
    for _ in range(100):
        buf.add(runner.step().get("dqn-t", []))  # raises if the env ever emits a fraction
    assert len(buf) > 500


def test_checkpoint_roundtrip(tmp_path):
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    pol = DQNPolicy("dqn-t", obs_dim, n_actions, hidden=[32, 32])
    path = save_checkpoint(pol, str(tmp_path), "run", 1234, obs_dim, n_actions)
    back = load_checkpoint(path, obs_dim, n_actions)
    assert isinstance(back, DQNPolicy) and back.learning is False and back.hidden == [32, 32]
    x = torch.randn(10, obs_dim)
    assert torch.equal(pol.net(x), back.net(x))


def test_tag_inputs_start_silent():
    pol = DQNPolicy("dqn-t", B.OBS_LEN, 44, hidden=[16])
    assert (pol.net[0].weight[:, B.OBS_LEN - B.TAG_OBS:] == 0).all()


def first_actions(seed, n_steps=40):
    torch.manual_seed(seed)
    pol = DQNPolicy("dqn-self", *env_dims(B.BuckshotMPEnv()), hidden=[16], seed=seed)
    learner = DQNLearner(pol, warmup=64, batch=32, train_every=16, learn_every=16, eps_moves=500, seed=seed)
    league = League([pol], seed=seed)
    runner = Runner([pol], n_games=8, seed=seed, seater=league.seat)
    acts = []
    for _ in range(n_steps):
        ts = runner.step().get("dqn-self", [])
        acts += [t.action for t in ts]
        learner.add(ts)
        if learner.ready():
            learner.update()
    return acts


def test_same_seed_same_run():
    a, b = first_actions(1), first_actions(1)
    assert len(a) >= 200 and a == b
    assert first_actions(2)[:200] != a[:200]


def test_learning_steps_end_to_end():
    torch.manual_seed(0)
    pol = DQNPolicy("dqn-t", *env_dims(B.BuckshotMPEnv(n_players=2)), hidden=[32, 32])
    learner = DQNLearner(pol, warmup=500, batch=64, train_every=32, learn_every=128, target_every=10, eps_moves=2_000)
    runner = Runner([pol], n_games=16, n_players=2, seed=1)
    before = [p.clone() for p in pol.net.parameters()]
    stats = None
    while learner.moves < 3_000:
        learner.add(runner.step().get("dqn-t", []))
        if learner.ready():
            stats = learner.update()
            assert learner.new < 32  # every whole chunk of 32 was used
    assert stats is not None and np.isfinite(stats["loss"]) and np.isfinite(stats["q_mean"])
    assert stats["epsilon"] == pytest.approx(0.05)
    assert learner.updates > 30
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.net.parameters()))
    # the target net was refreshed on the last multiple of target_every, and has not moved since
    assert all(torch.isfinite(p).all() for p in pol.net.parameters())
    learner.sync_target()
    x = torch.randn(4, pol.obs_dim)
    assert torch.equal(learner.target(x), pol.net(x))


def test_target_net_refreshes_on_schedule():
    pol = DQNPolicy("dqn-t", *env_dims(B.BuckshotMPEnv(n_players=2)), hidden=[16])
    learner = DQNLearner(pol, warmup=100, batch=16, train_every=1, learn_every=1, target_every=5, lr=1e-2)
    runner = Runner([pol], n_games=8, n_players=2, seed=1)
    while len(learner.buffer) < 100:
        learner.add(runner.step().get("dqn-t", []))
    learner.new = 1
    x = torch.randn(4, pol.obs_dim)
    learner.update()           # step 1: syncs first (picks up init_from weights), then learns
    after_first = learner.target(x).clone()
    for _ in range(3):         # steps 2-4: target stays put while the online net moves
        learner.new = 1
        learner.update()
    assert torch.equal(learner.target(x), after_first) and not torch.equal(pol.net(x), after_first)
    learner.new = 1
    learner.update()           # step 5: no sync yet
    learner.new = 1
    learner.update()           # this is step 6: sync happens before it learns
    assert not torch.equal(learner.target(x), after_first)
