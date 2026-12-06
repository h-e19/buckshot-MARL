"""League tests: seat shares, a learner at every table, the pool, frozen snapshots."""
import os
import sys
from collections import Counter

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from marl.learners.ppo import PPOPolicy  # noqa: E402
from marl.league import League  # noqa: E402
from marl.policies.bots import HeuristicPolicy, RandomPolicy  # noqa: E402
from marl.types import env_dims  # noqa: E402

SEATS = ["p0", "p1", "p2", "p3"]


def small_ppo(name="ppo"):
    return PPOPolicy(name, *env_dims(B.BuckshotMPEnv()), hidden=[16, 16])


def kinds(league, n_games):
    """Count of seats per kind over n_games seatings."""
    out = Counter()
    for _ in range(n_games):
        for p in league.seat(SEATS).values():
            out["latest" if p.learning else "bot" if p in league.bots else "past"] += 1
    return out


def test_empty_league_is_self_play():
    ppo = small_ppo()
    league = League([ppo], bots=[HeuristicPolicy()], bot=0.0)
    assert all(p is ppo for _ in range(50) for p in league.seat(SEATS).values())
    no_bots = League([ppo])  # past share with an empty pool also falls back to the learner
    assert all(p is ppo for _ in range(50) for p in no_bots.seat(SEATS).values())


def test_seat_shares_follow_the_mix():
    ppo = small_ppo()
    league = League([ppo], bots=[HeuristicPolicy()], seed=3)
    for m in (100, 200, 300):
        league.snapshot(m)
    c = kinds(league, 5000)
    total = sum(c.values())
    # the at-least-one-learner rule lifts latest from 0.5 to about 0.516
    assert abs(c["latest"] / total - 0.516) < 0.02
    assert abs(c["past"] / total - 0.4) < 0.02
    assert abs(c["bot"] / total - 0.1) < 0.02
    assert league.stats()["league/pool_size"] == 3


def test_every_game_has_a_learner():
    league = League([small_ppo()], bots=[HeuristicPolicy()], latest=0.0, past=0.0, bot=1.0)
    for _ in range(200):
        seating = league.seat(SEATS)
        assert sum(p.learning for p in seating.values()) == 1


def test_snapshots_are_frozen_copies():
    ppo = small_ppo()
    league = League([ppo])
    snap, = league.snapshot(1000)
    assert snap.name == "ppo@1000" and snap.learning is False and ppo.learning is True
    assert snap is not ppo and snap.net is not ppo.net
    obs = np.random.default_rng(0).random((8, ppo.obs_dim), dtype=np.float32)
    mask = np.ones((8, ppo.n_actions), dtype=np.int8)
    assert (snap.act(obs, mask, explore=False)[0] == ppo.act(obs, mask, explore=False)[0]).all()
    for p in ppo.net.parameters():  # training the learner must not move the snapshot
        p.data += 1.0
    assert not all((a == b).all() for a, b in zip(snap.net.parameters(), ppo.net.parameters()))


def test_pool_keeps_newest_and_names_are_unique():
    league = League([small_ppo()], max_snapshots=3)
    for m in range(1, 6):
        league.snapshot(m)
    assert [p.name for p in league.pool] == ["ppo@3", "ppo@4", "ppo@5"]
    with pytest.raises(ValueError):
        league.snapshot(5)
    with pytest.raises(ValueError):
        league.add(RandomPolicy(name="ppo"))


def test_from_config():
    ppo = small_ppo()
    assert all(p is ppo for p in League.from_config({}, [ppo]).seat(SEATS).values())
    league = League.from_config({"latest": 0.5, "past": 0.4, "bot": 0.1, "bots": ["heuristic", "random"],
                                 "max_snapshots": 5}, [ppo])
    assert league.shares == {"latest": 0.5, "past": 0.4, "bot": 0.1}
    assert [b.algo for b in league.bots] == ["heuristic", "random"] and league.max_snapshots == 5
    assert [b.algo for b in League.from_config({"bots": ["tit_for_tat"]}, [ppo]).bots] == ["tit_for_tat"]
