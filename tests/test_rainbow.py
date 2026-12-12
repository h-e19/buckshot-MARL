"""Rainbow tests: legal moves, noise on and off, C51 targets by hand, n-step rows, prioritised replay,
checkpoints, seeding, and a short training run."""
import os
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marl import train  # noqa: E402
from marl.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from marl.league import League, freeze  # noqa: E402
from marl.learners.rainbow import RainbowLearner, RainbowPolicy, distributional_targets  # noqa: E402
from marl.replay import PrioritizedReplayBuffer  # noqa: E402
from marl.runner import Runner, seat_tags  # noqa: E402
from marl.types import Policy, Transition, env_dims  # noqa: E402
import buckshot_env as B  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def random_masks(n, n_actions=44, k=3, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n_actions), np.int8)
    for row in mask:
        row[rng.choice(n_actions, size=k, replace=False)] = 1
    return mask


def test_policy_contract_and_legal_moves():
    pol = RainbowPolicy("rb-t", 65, 44, hidden=[32])
    assert isinstance(pol, Policy) and pol.algo == "rainbow" and pol.tag in B.TAG_NAMES
    assert seat_tags({"p0": pol})["tags"]["p0"] == "dqn"
    mask = random_masks(500)
    obs = np.random.default_rng(1).normal(size=(500, 65)).astype(np.float32)
    for explore in (True, False):
        a, ex = pol.act(obs, mask, explore=explore)
        assert mask[np.arange(500), a].all() and len(ex) == 500


def test_noise_only_when_exploring():
    pol = RainbowPolicy("rb-t", 8, 5, hidden=[16], noise_std=2.0, seed=1)
    x = torch.randn(64, 8)
    pol.act(x.numpy(), np.ones((64, 5), np.int8), explore=False)
    q1, q2 = pol.q_values(x), pol.q_values(x)
    assert torch.equal(q1, q2)  # noise off: the mean weights
    pol.act(x.numpy(), np.ones((64, 5), np.int8), explore=True)
    qa = pol.q_values(x)
    pol.act(x.numpy(), np.ones((64, 5), np.int8), explore=True)
    assert not torch.equal(qa, pol.q_values(x))  # a fresh noise draw per act


def test_tag_inputs_start_silent():
    pol = RainbowPolicy("rb-t", B.OBS_LEN, 44, hidden=[16])
    assert (pol.net.trunk[0].weight[:, B.OBS_LEN - B.TAG_OBS:] == 0).all()


class Const(nn.Module):
    """A 'network' that returns fixed probabilities over 3 atoms for each of its actions, whatever the input."""
    def __init__(self, probs):
        super().__init__()
        self.logp = torch.tensor(probs, dtype=torch.float32).clamp_min(1e-12).log()

    def forward(self, x):
        return self.logp.expand(len(x), -1, -1)


def test_distributional_targets_by_hand():
    support = torch.tensor([-1.0, 0.0, 1.0])
    # online: action 0 has mean 0.8, action 1 mean 0.2, action 2 mean -1
    online = Const([[0.1, 0.0, 0.9], [0.0, 0.8, 0.2], [1.0, 0.0, 0.0]])
    # target: action 0 is surely +1, action 1 surely 0, action 2 surely -1
    target = Const([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    next_mask = torch.tensor([[1, 1, 1],    # online picks 0; target says +1; 0 + 0.5 * 1 = 0.5
                              [0, 1, 1],    # 0 illegal: online picks 1; target says 0; 0.25 + 0.5 * 0 = 0.25
                              [1, 1, 1],    # terminated: all mass on the reward, -0.5
                              [0, 0, 0],    # no legal next action, not flagged: also just the reward, 1.0
                              [1, 1, 1]])   # 0.9 + 1 * 1 = 1.9, clipped to the top atom
    reward = torch.tensor([0.0, 0.25, -0.5, 1.0, 0.9])
    term = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    discount = torch.tensor([0.5, 0.5, 0.5, 0.5, 1.0])
    m = distributional_targets(online, target, support, reward, torch.zeros(5, 2), next_mask, term, discount)
    want = torch.tensor([[0.0, 0.5, 0.5],
                         [0.0, 0.75, 0.25],
                         [0.5, 0.5, 0.0],
                         [0.0, 0.0, 1.0],
                         [0.0, 0.0, 1.0]])
    assert torch.allclose(m, want, atol=1e-6)
    assert torch.allclose(m.sum(-1), torch.ones(5))


def seat_moves(seat, rewards, game_id=0, end="terminated"):
    """One seat's transitions in a game; obs[0] numbers the move, the last one ends the game for it."""
    out = []
    for k, r in enumerate(rewards):
        last = k == len(rewards) - 1
        out.append(Transition(obs=np.full(4, k, np.float32), mask=np.ones(3, np.int8), action=k % 3,
                              reward=float(r), next_obs=np.full(4, k + 1, np.float32), next_mask=np.ones(3, np.int8),
                              terminated=last and end == "terminated", truncated=last and end == "truncated",
                              game_id=game_id, seat=seat))
    return out


def test_n_step_rows():
    pol = RainbowPolicy("rb-t", 4, 3, hidden=[8])
    learner = RainbowLearner(pol, n_step=3, gamma=0.5, buffer=100, warmup=1)
    a, b = seat_moves("p0", [1, 2, 4, 8, 16]), seat_moves("p1", [0, 0, 1], end="truncated")
    mixed = [a[0], b[0], a[1], b[1], a[2], b[2], a[3], a[4]]  # two seats interleaved, as the runner emits them
    rows, disc = learner.n_step(mixed[:3])
    assert rows == []  # nobody has 3 moves yet
    rows2, disc2 = learner.n_step(mixed[3:])
    rows, disc = rows + rows2, disc + disc2
    p0 = [(r, d) for r, d in zip(rows, disc) if r.seat == "p0"]
    p1 = [(r, d) for r, d in zip(rows, disc) if r.seat == "p1"]
    assert [r.obs[0] for r, _ in p0] == [0, 1, 2, 3, 4] and [r.obs[0] for r, _ in p1] == [0, 1, 2]
    r0, d0 = p0[0]
    assert r0.reward == 1 + 0.5 * 2 + 0.25 * 4 and d0 == 0.125 and r0.next_obs[0] == 3 and not r0.terminated
    r3, d3 = p0[3]  # flushed at the end: two moves left
    assert r3.reward == 8 + 0.5 * 16 and d3 == 0.25 and r3.terminated
    r4, d4 = p0[4]
    assert r4.reward == 16 and d4 == 0.5 and r4.terminated and r4.next_obs[0] == 5
    assert all(r.truncated and not r.terminated for r, _ in p1[1:])  # truncated rows keep bootstrapping
    assert learner.open == {}  # finished seats are forgotten


def flat_rows(n, start=0):
    return [Transition(obs=np.full(4, (start + i) % 10, np.float32), mask=np.ones(3, np.int8), action=0,
                       reward=float(start + i), next_obs=np.zeros(4, np.float32), next_mask=np.ones(3, np.int8),
                       terminated=False, truncated=False) for i in range(n)]


def test_prioritized_replay_follows_priorities():
    buf = PrioritizedReplayBuffer(8, 4, 3, alpha=1.0, eps=0.0, seed=3)
    buf.add(flat_rows(4), discount=[0.1, 0.2, 0.3, 0.4])
    s = buf.sample(400)
    assert set(s["reward"].numpy().astype(int)) == {0, 1, 2, 3}  # new rows share the top priority
    assert torch.allclose(s["discount"], (s["reward"] + 1) / 10)  # discounts stay with their rows
    buf.update_priorities(np.arange(4), [1.0, 1.0, 1.0, 7.0])
    s = buf.sample(1000, beta=1.0)
    share = (s["reward"] == 3).float().mean().item()
    assert share == pytest.approx(0.7, abs=0.03)
    w = s["weight"].numpy()
    # weight ~ 1 / (N * P): row 3 (P 0.7) weighs 0.1/0.7 of the others (P 0.1)
    assert w.max() == 1.0 and np.allclose(w[s["reward"].numpy() == 3], 1 / 7)
    buf.add(flat_rows(6, start=10))  # wraps: rows 0, 1 are overwritten
    assert sorted(buf.reward) == [2, 3, 10, 11, 12, 13, 14, 15]
    assert buf.max_priority == 7.0 and buf.tree.total() == pytest.approx(1 + 7 + 6 * 7)


def test_checkpoint_roundtrip_and_frozen_copy(tmp_path):
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    pol = RainbowPolicy("rb-t", obs_dim, n_actions, hidden=[32, 32], atoms=21, v_min=-2.0)
    path = save_checkpoint(pol, str(tmp_path), "run", 1234, obs_dim, n_actions)
    back = load_checkpoint(path, obs_dim, n_actions)
    assert isinstance(back, RainbowPolicy) and back.learning is False and back.atoms == 21 and back.v_min == -2.0
    obs, mask = np.random.default_rng(0).normal(size=(10, obs_dim)).astype(np.float32), random_masks(10)
    assert (pol.act(obs, mask, explore=False)[0] == back.act(obs, mask, explore=False)[0]).all()
    snap = freeze(pol, "rb-t@250000")
    assert snap.learning is False and (snap.act(obs, mask, explore=False)[0] == back.act(obs, mask, explore=False)[0]).all()


def first_actions(seed, n_steps=40):
    torch.manual_seed(seed)
    pol = RainbowPolicy("rb-self", *env_dims(B.BuckshotMPEnv()), hidden=[16], seed=seed)
    learner = RainbowLearner(pol, warmup=64, batch=32, train_every=16, learn_every=16, seed=seed)
    league = League([pol], seed=seed)
    runner = Runner([pol], n_games=8, seed=seed, seater=league.seat)
    acts, stats = [], []
    for _ in range(n_steps):
        ts = runner.step().get("rb-self", [])
        acts += [t.action for t in ts]
        learner.add(ts)
        if learner.ready():
            stats.append(learner.update())
    return acts, stats


def test_same_seed_same_run_and_learning_happens():
    a1, s1 = first_actions(4)
    a2, _ = first_actions(4)
    assert a1 == a2
    assert s1 and all(np.isfinite(s["loss"]) for s in s1) and s1[-1]["updates"] > 0
    assert 0.4 <= s1[-1]["beta"] < 1.0


def test_train_entry_point_runs(tmp_path):
    os.chdir(ROOT)
    train.main(["configs/selfplay_rainbow.toml", "--set", f"run.store=\"{tmp_path.as_posix()}\"", "run.name=t",
                "run.total_moves=3000", "run.eval_every=2000", "run.eval_games=8", "run.checkpoint_every=2000",
                "env.n_games=8", "rainbow.hidden=[16]", "rainbow.warmup=500", "rainbow.learn_every=256",
                "league.snapshot_every=1000"])
    out = tmp_path / "t"
    assert (out / "DONE").exists()
    ckpts = os.listdir(out / "ckpt")
    assert ckpts and all(c.startswith("rainbow-self-") for c in ckpts)
    back = load_checkpoint(str(out / "ckpt" / sorted(ckpts)[-1]))
    assert isinstance(back, RainbowPolicy) and back.hidden == [16]
