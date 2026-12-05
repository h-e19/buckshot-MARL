"""Environment tests. Run with `python -m pytest tests` or `python tests/test_env.py`."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
import behavior  # noqa: E402

N_GAMES = 300


def play_random(n_players, seed):
    """One random-legal game. Returns (env, total reward per agent, moves played)."""
    env = B.BuckshotMPEnv(n_players=n_players)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    got = {a: 0.0 for a in env.possible_agents}
    moves = 0
    for agent in env.agent_iter():
        obs, r, term, trunc, _ = env.last()
        got[agent] += r
        if term or trunc:
            env.step(None)
            continue
        env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
        moves += 1
    return env, got, moves


@pytest.mark.parametrize("n", [2, 3, 4])
def test_pettingzoo_api(n):
    from pettingzoo.test import api_test
    api_test(B.env(n_players=n), num_cycles=200)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_fixed_sizes(n):
    env = B.BuckshotMPEnv(n_players=n)
    env.reset(seed=0)
    assert env.observation_space("p0")["observation"].shape == (65,)
    assert env.n_actions == 44


@pytest.mark.parametrize("n", [2, 3, 4])
def test_random_games_rewards_by_place(n):
    expected = tuple(sorted(round(B.rank_reward(p, n), 3) for p in range(1, n + 1)))
    for seed in range(N_GAMES):
        env, got, _ = play_random(n, seed)
        assert abs(sum(got.values())) < 1e-9, "rewards must sum to zero"
        if not any(env.truncations.values()):
            assert tuple(sorted(round(v, 3) for v in got.values())) == expected


def test_shoot_offset_zero_is_self():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=1)
    env.agent_selection = "p2"
    env.shells = [1, 0]
    env.pub_live, env.pub_blank = 1, 1
    hp = env.hp["p2"]
    env.step(env.A_SHOOT + 0)
    assert env.hp["p2"] == hp - 1
    assert env.decode(0) == "shoot self"


def test_steal_takes_from_chosen_victim():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=2)
    env.agent_selection = "p1"
    env.shells = [0, 0, 1]
    env.pub_live, env.pub_blank = 1, 2
    for s in env.seats:
        env.inv[s][:] = 0
    env.inv["p1"][B.ADREN] = 1
    env.inv["p2"][B.BEER] = 1
    env.inv["p3"][B.BEER] = 1
    act = env.A_STEAL + 1 * len(B.STEALABLE) + B.STEALABLE.index(B.BEER)  # beer from +2 = p3
    assert env.decode(act) == "steal beer from +2"
    env.step(act)
    assert env.inv["p3"][B.BEER] == 0 and env.inv["p2"][B.BEER] == 1


def test_jam_flag_clears_when_skip_is_served():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=3)
    env.agent_selection = "p0"
    env.shells = [0, 1, 1, 0]
    env.pub_live, env.pub_blank = 2, 2
    for s in env.seats:
        env.inv[s][:] = 0
    env.inv["p0"][B.JAMMER] = 1
    env.step(env.A_JAM + 0)            # jam +1 = p1
    assert env.jammed["p1"]
    env.step(env.A_SHOOT + 2)          # blank at p2: turn passes, p1 is skipped
    assert env.agent_selection == "p2"
    assert not env.jammed["p1"]
    assert any(e["type"] == "skip" and e["seat"] == "p1" for e in env.events)


@pytest.mark.parametrize("n", [2, 3])
def test_empty_seats_are_zero_and_untargetable(n):
    for seed in range(50):
        env = B.BuckshotMPEnv(n_players=n)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for agent in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            assert agent in env.possible_agents
            if term or trunc:
                env.step(None)
                continue
            me = env.seats.index(agent)
            for off in range(B.SEATS):
                if (me + off) % B.SEATS >= n:
                    assert obs["action_mask"][env.A_SHOOT + off] == 0
                    row = obs["observation"][off * B.PER_PLAYER_OBS:(off + 1) * B.PER_PLAYER_OBS]
                    assert not row.any()
            env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))


def test_event_log_and_sure_odds():
    games, _ = behavior.run_games({"r": behavior.random_policy}, 200, n_players=4, seed=7)
    for events in games:
        types = [e["type"] for e in events]
        assert "start" in types and types[-1] == "end"
        for e in events:
            if e["type"] == "action" and e["kind"] == "shoot" and e["p_live"] in (0.0, 1.0):
                assert (e["shell"] == "live") == (e["p_live"] == 1.0), "a 'sure' chamber was wrong"


def test_logging_off_changes_nothing():
    a = B.BuckshotMPEnv(n_players=4)
    b = B.BuckshotMPEnv(n_players=4, log_events=False)
    for env in (a, b):
        env.reset(seed=11)
    rng_a, rng_b = np.random.default_rng(0), np.random.default_rng(0)
    for (agent_a, agent_b) in zip(a.agent_iter(), b.agent_iter()):
        oa, ob = a.last()[0], b.last()[0]
        assert agent_a == agent_b
        assert np.array_equal(oa["observation"], ob["observation"])
        if a.terminations[agent_a] or a.truncations[agent_a]:
            a.step(None), b.step(None)
            continue
        a.step(int(rng_a.choice(np.flatnonzero(oa["action_mask"]))))
        b.step(int(rng_b.choice(np.flatnonzero(ob["action_mask"]))))
    assert b.events == []


@pytest.mark.parametrize("n", [2, 3, 4])
def test_loads_come_from_the_game_batches(n):
    """Each deck pass deals every batch for N exactly once, then refills."""
    env = B.BuckshotMPEnv(n_players=n)
    env.reset(seed=5)
    batches = B.SHELL_BATCHES[n]
    dealt = [(env.pub_live, env.pub_blank)]
    for _ in range(2 * len(batches) - 1):
        env._load_shells()
        dealt.append((env.pub_live, env.pub_blank))
        assert sum(env.shells) == env.pub_live and len(env.shells) <= B.MAX_SHELLS
    for k in range(2):
        assert sorted(dealt[k * len(batches):(k + 1) * len(batches)]) == sorted(batches)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
