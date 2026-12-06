"""NFSP tests: mode mixing, greedy-action reservoir, average policy, checkpoints, init_from, one update."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marl.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from marl.learners.dqn import DQNPolicy  # noqa: E402
from marl.learners.nfsp import NFSPLearner, NFSPPolicy  # noqa: E402
from marl.league import freeze  # noqa: E402
from marl.replay import ReservoirBuffer  # noqa: E402
from marl.runner import Runner  # noqa: E402
from marl.types import Policy, Transition, env_dims  # noqa: E402
import buckshot_env as B  # noqa: E402


def random_masks(n, n_actions=44, k=3, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n_actions), np.int8)
    for row in mask:
        row[rng.choice(n_actions, size=k, replace=False)] = 1
    return mask


def make_transitions(n, obs_dim=6, n_actions=4, start=0, br=False):
    out = []
    for i in range(n):
        j = start + i
        out.append(Transition(
            obs=np.full(obs_dim, j % 100, np.float32), mask=np.ones(n_actions, np.int8),
            action=j % n_actions, reward=float(j), next_obs=np.zeros(obs_dim, np.float32),
            next_mask=np.ones(n_actions, np.int8), terminated=j % 2 == 0, truncated=False,
            extras={"br": br, "br_action": j % n_actions}))
    return out


# --------------------------------------------------------------------- policy


def test_policy_contract_and_legal_moves():
    pol = NFSPPolicy("nfsp-t", 65, 44, seed=0)
    assert isinstance(pol, Policy) and pol.algo == "nfsp"
    assert hasattr(pol, "net") and hasattr(pol, "avg_net")
    mask = random_masks(500)
    obs = np.random.default_rng(1).normal(size=(500, 65)).astype(np.float32)
    for eta in (0.0, 0.1, 1.0):
        pol.eta = eta
        for eps in (1.0, 0.3, 0.0):
            pol.epsilon = eps
            for explore in (True, False):
                a, ex = pol.act(obs, mask, explore=explore)
                assert mask[np.arange(500), a].all()
                assert len(ex) == 500 and all("br" in e for e in ex)


def test_eta_chooses_best_response_rows():
    pol = NFSPPolicy("nfsp-t", 8, 5, hidden=[8], seed=3, eta=1.0)
    obs = np.zeros((1000, 8), np.float32)
    mask = np.ones((1000, 5), np.int8)
    _, ex = pol.act(obs, mask, explore=True)
    assert all(e["br"] for e in ex)

    pol.eta = 0.0
    _, ex = pol.act(obs, mask, explore=True)
    assert not any(e["br"] for e in ex)


def test_frozen_policy_always_samples_the_average_net():
    pol = NFSPPolicy("nfsp-t", 8, 5, hidden=[8], seed=3, eta=1.0)
    pol.learning = False
    _, ex = pol.act(np.zeros((100, 8), np.float32), np.ones((100, 5), np.int8), explore=True)
    assert not any(e["br"] for e in ex)
    # and a league snapshot behaves the same way
    snap = freeze(pol, "nfsp-t@1")
    _, ex = snap.act(np.zeros((100, 8), np.float32), np.ones((100, 5), np.int8), explore=True)
    assert not any(e["br"] for e in ex)


def set_avg_constant(pol, q):
    with torch.no_grad():
        for p in pol.avg_net.parameters():
            p.zero_()
        pol.avg_net[-1].bias.copy_(torch.tensor(q, dtype=torch.float32))


def test_eval_argmax_and_sampling_respect_the_mask():
    pol = NFSPPolicy("nfsp-t", 4, 5, hidden=[4], seed=0, eval_mode="argmax")
    set_avg_constant(pol, [0.1, 0.9, 0.5, 0.3, 0.7])
    mask = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], np.int8)  # best illegal in both rows
    a, _ = pol.act(np.zeros((2, 4), np.float32), mask, explore=False)
    assert list(a) == [2, 1]

    pol.eval_mode = "sample"
    set_avg_constant(pol, [0.0] * 5)  # equal logits: sampled uniformly over legal actions
    m = np.tile(np.array([1, 0, 1, 0, 1], np.int8), (30_000, 1))
    a, _ = pol.act(np.zeros((30_000, 4), np.float32), m, explore=False)
    counts = np.bincount(a, minlength=5)
    assert counts[1] == counts[3] == 0
    assert np.allclose(counts[[0, 2, 4]] / 30_000, 1 / 3, atol=0.015)


def test_tag_inputs_start_silent_on_both_nets():
    pol = NFSPPolicy("nfsp-t", B.OBS_LEN, 44, hidden=[16])
    assert (pol.net[0].weight[:, B.OBS_LEN - B.TAG_OBS:] == 0).all()
    assert (pol.avg_net[0].weight[:, B.OBS_LEN - B.TAG_OBS:] == 0).all()


# ------------------------------------------------------------------ reservoir


def test_reservoir_keeps_a_uniform_sample_of_capacity():
    buf = ReservoirBuffer(3, 6, 4, seed=0)
    buf.add(make_transitions(10))  # 10 offered, 3 kept
    assert len(buf) == 3 and buf.seen == 10
    assert len(set(buf.obs[:, 0])) == 3  # rows are distinct
    assert set(buf.obs[:, 0]).issubset(set(range(10)))


def test_reservoir_sampling_is_seeded_and_rows_stay_together():
    a, b = ReservoirBuffer(50, 6, 4, seed=7), ReservoirBuffer(50, 6, 4, seed=7)
    for buf in (a, b):
        buf.add(make_transitions(80, br=True))
    sa, sb = a.sample(32), b.sample(32)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    # rows stay together: obs value j was stored with action j % 4
    obs = sa["obs"][:, 0].numpy().astype(int)
    assert (sa["action"].numpy() == obs % 4).all()
    assert set(obs).issubset(set(range(80)))


def test_reservoir_rejects_fractional_observations():
    t = make_transitions(1)
    t[0].obs = t[0].obs + 0.5
    with pytest.raises(ValueError):
        ReservoirBuffer(10, 6, 4).add(t)


# ---------------------------------------------------------------- checkpoints


def test_checkpoint_roundtrip_keeps_both_nets(tmp_path):
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    pol = NFSPPolicy("nfsp-t", obs_dim, n_actions, hidden=[32, 32], eta=0.2,
                     eval_mode="argmax", seed=5)
    path = save_checkpoint(pol, str(tmp_path), "run", 1234, obs_dim, n_actions)
    back = load_checkpoint(path, obs_dim, n_actions)
    assert isinstance(back, NFSPPolicy) and back.learning is False
    assert back.eta == 0.2 and back.eval_mode == "argmax"
    x = torch.randn(10, obs_dim)
    assert torch.equal(pol.net(x), back.net(x))
    assert torch.equal(pol.avg_net(x), back.avg_net(x))


def test_init_from_dqn_checkpoint_loads_the_q_net_only(tmp_path):
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv(n_players=2))
    src_pol = DQNPolicy("dqn-src", obs_dim, n_actions, hidden=[32, 32], seed=1)
    path = save_checkpoint(src_pol, str(tmp_path), "run", 999, obs_dim, n_actions)
    src = load_checkpoint(path, obs_dim, n_actions)

    pol = NFSPPolicy("nfsp-t", obs_dim, n_actions, hidden=[32, 32], seed=2)
    pol.net.load_state_dict(src.net.state_dict())  # what train.py's run.init_from does

    x = torch.randn(10, obs_dim)
    assert torch.equal(pol.net(x), src.net(x))
    assert not torch.equal(pol.avg_net(x), src.net(x))
    assert not all(torch.equal(a, b) for a, b in zip(pol.net.state_dict().values(),
                                                    pol.avg_net.state_dict().values()))


# -------------------------------------------------------------- end to end


def first_actions(seed, n_steps=40):
    torch.manual_seed(seed)
    pol = NFSPPolicy("nfsp-self", *env_dims(B.BuckshotMPEnv(n_players=2)),
                     hidden=[16], eta=0.5, seed=seed)
    learner = NFSPLearner(pol, warmup=64, batch=32, train_every=16, learn_every=16,
                          eps_moves=500, reservoir=512, avg_warmup=64, avg_batch=32, seed=seed)
    runner = Runner([pol], n_games=8, n_players=2, seed=seed)
    acts = []
    for _ in range(n_steps):
        ts = runner.step().get("nfsp-self", [])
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
    pol = NFSPPolicy("nfsp-t", *env_dims(B.BuckshotMPEnv(n_players=2)),
                     hidden=[32, 32], eta=0.5, seed=1)
    learner = NFSPLearner(pol, warmup=200, batch=32, train_every=16, learn_every=64,
                          target_every=10, eps_moves=2_000, reservoir=4_096,
                          avg_warmup=64, avg_batch=32, seed=1)
    runner = Runner([pol], n_games=8, n_players=2, seed=1)
    before = [p.clone() for p in pol.avg_net.parameters()]
    br_rows, stats, last_reservoir = 0, None, 0
    while learner.moves < 2_000:
        ts = runner.step().get("nfsp-t", [])
        br_rows += sum(bool(t.extras.get("br")) for t in ts)
        learner.add(ts)
        if learner.ready():
            stats = learner.update()
            last_reservoir = len(learner.reservoir)

    assert stats is not None
    assert np.isfinite(stats["rl/loss"]) and np.isfinite(stats["sl/loss"])
    assert learner.br.updates > 0 and learner.avg_updates > 0
    assert len(learner.reservoir) == br_rows < learner.reservoir.capacity
    assert stats["sl/reservoir"] == last_reservoir
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.avg_net.parameters()))
    assert all(torch.isfinite(p).all() for p in pol.net.parameters())
    assert all(torch.isfinite(p).all() for p in pol.avg_net.parameters())


def test_reservoir_stores_the_greedy_not_the_explored_action():
    pol = NFSPPolicy("nfsp-t", 8, 5, hidden=[8], seed=0, eta=1.0)
    learner = NFSPLearner(pol, reservoir=64, avg_warmup=64, avg_batch=8, seed=0)
    with torch.no_grad():  # constant Q: action 2 is best, action 1 is illegal
        for p in pol.net.parameters():
            p.zero_()
        pol.net[-1].bias.copy_(torch.tensor([0.1, 0.9, 0.5, 0.2, 0.3]))
    pol.epsilon = 1.0  # actual moves are random, so they differ from the greedy action
    mask = np.tile(np.array([1, 0, 1, 1, 1], np.int8), (40, 1))
    learner.add([Transition(obs=np.zeros(8, np.float32), mask=mask[i], action=0, reward=0.0,
                            next_obs=np.zeros(8, np.float32), next_mask=np.ones(5, np.int8),
                            terminated=False, truncated=False, extras=e)
                 for i, e in enumerate(pol.act(np.zeros((40, 8), np.float32), mask)[1])])
    assert (learner.reservoir.action[:learner.reservoir.size] == 2).all()
