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
    assert env.observation_space("p0")["observation"].shape == (B.OBS_LEN,) == (148,)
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



def recent_block(env, agent):
    """(3 other seats x 14 counters, [live, blank] spent) from agent's observation."""
    tail = env.observe(agent)["observation"][B.BASE_OBS:B.OBS_V2]
    return tail[:-2].reshape(B.SEATS - 1, B.RECENT_PER_SEAT), tail[-2:]


def test_recent_events_since_my_last_turn():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=4)
    env.agent_selection = "p1"
    env.shells = [1, 0, 0, 0, 1]
    env.pub_live, env.pub_blank = 2, 3
    for s in env.seats:
        env.inv[s][:] = 0
        env.hp[s] = env.hp_start[s] = 4
    env.inv["p1"][[B.GLASS, B.SAW]] = 1
    env.inv["p3"][B.BEER] = 1
    env.jammed["p2"] = True
    item = lambda k: env.A_ITEM + B.UNTARGETED.index(k)  # noqa: E731

    env.step(item(B.GLASS))
    env.step(item(B.SAW))
    env.step(env.A_SHOOT + 3)          # p1 shoots +3 = p0: live, sawed, 2 damage
    assert env.agent_selection == "p3"  # p2 skipped
    env.step(item(B.BEER))             # racks a blank
    env.step(env.A_SHOOT + 0)          # blank on self: keeps the turn
    env.step(env.A_SHOOT + 1)          # blank at +1 = p0: turn passes
    assert env.agent_selection == "p0"

    seats, spent = recent_block(env, "p0")
    p1, p2, p3 = seats                 # offsets +1, +2, +3 from p0
    assert list(p1[:5]) == [0, 1, 0, 2, 0]
    assert p1[5 + B.GLASS] == 1 and p1[5 + B.SAW] == 1 and p1[5:].sum() == 2
    assert not p2.any()
    assert list(p3[:5]) == [1, 1, 0, 0, 0]
    assert p3[5 + B.BEER] == 1 and p3[5:].sum() == 1
    assert list(spent) == [1, 3]

    # p2 saw p1 shoot someone else
    p2_view, _ = recent_block(env, "p2")
    assert list(p2_view[2][:5]) == [0, 0, 1, 0, 2]  # p1 is +3 from p2
    # p1's window started when its turn ended: only p3's moves, and p3 shooting p0 is "others"
    p1_view, p1_spent = recent_block(env, "p1")
    p2_, p3_, p0_ = p1_view            # offsets +1, +2, +3 from p1
    assert not p2_.any() and not p0_.any()
    assert list(p3_[:5]) == [1, 0, 1, 0, 0] and p3_[5 + B.BEER] == 1
    assert list(p1_spent) == [0, 3]


def test_recent_events_reset_when_turn_ends():
    env = B.BuckshotMPEnv(n_players=2)
    env.reset(seed=6)
    env.agent_selection = "p0"
    env.shells = [0, 0, 0, 1]
    env.pub_live, env.pub_blank = 1, 3
    env.step(env.A_SHOOT + 1)          # p0 shoots p1: blank, turn passes
    seats, spent = recent_block(env, "p1")
    assert seats[B.SEATS - 1 - 1][B.SHOT_ME] == 1 and list(spent) == [0, 1]
    env.step(env.A_SHOOT + 0)          # p1 shoots self: blank, keeps turn, block kept
    assert recent_block(env, "p1")[0][B.SEATS - 1 - 1][B.SHOT_ME] == 1
    env.step(env.A_SHOOT + 3)          # p1 shoots p0 (+3 at a 4-seat table): turn passes
    seats, spent = recent_block(env, "p1")
    assert not seats.any() and not spent.any()
    seats, spent = recent_block(env, "p0")
    assert seats[0][B.SHOT_SELF] == 1 and seats[0][B.SHOT_ME] == 1 and list(spent) == [0, 2]



def test_retaliation_and_grudge_by_hand():
    def shot(t, actor, target, hp):
        return {"type": "action", "t": t, "actor": actor, "kind": "shoot", "target": target,
                "item": None, "victim": None, "hp": hp, "leaders": [], "p_live": 0.5}
    hp = {s: 3 for s in ("p0", "p1", "p2", "p3")}
    game = [{"type": "start", "first": "p1"},
            shot(1, "p1", "p0", hp),   # p1 shoots p0
            shot(2, "p2", "p0", hp),   # p2 shoots p0: p0 has two shooters to answer
            shot(3, "p3", "p1", hp),
            shot(4, "p0", "p0", hp),   # p0's turn: a self-shot doesn't use up the answer
            shot(5, "p0", "p3", hp)]   # ... its first shot at an opponent misses both shooters
    s = behavior.summarize([game])
    # only p0 gets to answer (p1 never acts again): 0 hits where chance was 2/3
    assert s["retaliation_shots"] == 1 and s["retaliation_ratio"] == 0.0
    # p0 had been shot by p1 and p2 once each, p3 never: hitting p3 misses the grudge (2/3 chance)
    assert s["grudge_shots"] == 1 and s["grudge_ratio"] == 0.0


def test_targeting_ratios_skip_shots_with_equal_hp():
    def shot(t, actor, target, hp):
        top = max(hp.values())
        return {"type": "action", "t": t, "actor": actor, "kind": "shoot", "target": target, "item": None,
                "victim": None, "hp": hp, "leaders": [s for s in hp if hp[s] == top], "p_live": 1.0}
    tied = {"p0": 3, "p1": 3, "p2": 3, "p3": 3}
    mixed = {"p0": 3, "p1": 1, "p2": 2, "p3": 4}   # from p0: p1 weakest, p3 leader
    game = [{"type": "start", "first": "p0"}] + [shot(t, "p0", "p2", tied) for t in range(1, 10)] + [
        shot(10, "p0", "p1", mixed), shot(11, "p0", "p1", mixed)]
    s = behavior.summarize([game])
    assert s["shots_at_others"] == 11 and s["hp_choice_shots"] == 2
    # only the two mixed shots count: both hit the weakest (chance 1/3), never the leader
    assert abs(s["weakest_targeting_ratio"] - 3.0) < 1e-9 and s["leader_targeting_ratio"] == 0.0
    # with tied shots counted, 9 "perfect matches" would have pulled this to (9 + 2) / (9 + 2/3) = 1.14


def test_retaliation_ratio_finds_a_vengeful_policy():
    """A policy reading 'shot me' from the recent-events block shows up above chance."""
    def vengeful(obs, mask, rng):
        block = obs[B.BASE_OBS:B.OBS_V2 - 2].reshape(B.SEATS - 1, B.RECENT_PER_SEAT)
        back = [off for off in range(1, B.SEATS) if block[off - 1][B.SHOT_ME] and mask[off]]
        return back[0] if back else behavior.random_policy(obs, mask, rng)

    for policies, lo, hi in (({"random": behavior.random_policy}, 0.85, 1.15),
                             ({"vengeful": vengeful}, 1.5, 9.0)):
        s = behavior.summarize(*behavior.run_games(policies, 300, n_players=4, seed=0))
        assert lo < s["retaliation_ratio"] < hi, s["retaliation_ratio"]


def memory_block(env, agent):
    """(3 other seats x 4 game-long counters) from agent's observation."""
    o = env.observe(agent)["observation"]
    return o[B.OBS_V2:B.OBS_V2 + B.MEMORY_OBS].reshape(B.SEATS - 1, B.MEMORY_PER_SEAT)


def tag_block(env, agent):
    """(3 other seats x (one-hot over TAG_NAMES + frozen bit)) from agent's observation."""
    return env.observe(agent)["observation"][-B.TAG_OBS:].reshape(B.SEATS - 1, B.TAG_PER_SEAT)


def test_memory_lasts_the_whole_game():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=4)
    for s in env.seats:
        env.inv[s][:] = 0
        env.hp[s] = env.hp_start[s] = 4
    env.inv["p1"][[B.SAW, B.JAMMER, B.ADREN]] = 1
    env.inv["p0"][B.CIGS] = 1
    env.agent_selection = "p1"
    env.shells = [1, 0, 0, 1, 1]
    env.pub_live, env.pub_blank = 3, 2
    item = lambda k: env.A_ITEM + B.UNTARGETED.index(k)  # noqa: E731
    cigs = B.STEALABLE.index(B.CIGS)

    env.step(env.A_STEAL + 2 * len(B.STEALABLE) + cigs)  # p1 steals cigs from +3 = p0
    env.step(env.A_JAM + 1)            # p1 jams +2 = p3
    env.step(item(B.SAW))
    env.step(env.A_SHOOT + 3)          # p1 shoots p0: live, sawed, 2 damage; turn passes
    mem = memory_block(env, "p0")      # p0 sees p1 at offset +1
    assert list(mem[0]) == [1, 2, 1, 0]
    assert not mem[1:].any()
    assert list(memory_block(env, "p3")[1]) == [0, 0, 0, 1]  # p1 is +2 from p3: jammed me
    assert not memory_block(env, "p2").any()

    # p2 plays, the turn passes p3 (jammed) and comes back round: p0's memory of p1 is kept
    env.step(env.A_SHOOT + 2)          # p2 shoots +2 = p0: blank, turn passes
    assert list(memory_block(env, "p0")[0]) == [1, 2, 1, 0]
    assert list(memory_block(env, "p0")[1]) == [1, 0, 0, 0]  # p2 is +2 from p0
    env.reset(seed=5)
    assert not memory_block(env, "p0").any()


def test_tags_say_who_sits_where():
    env = B.BuckshotMPEnv(n_players=3)
    env.reset(seed=1, options={"tags": {"p0": "ppo", "p1": "dqn", "p2": "survivor"},
                               "frozen": {"p2": True}})
    t = tag_block(env, "p0")           # offsets +1 = p1, +2 = p2, +3 = empty seat
    assert t[0][B.TAG_NAMES.index("dqn")] == 1 and t[0].sum() == 1
    assert t[1][B.TAG_NAMES.index("survivor")] == 1 and t[1][-1] == 1 and t[1].sum() == 2
    assert not t[2].any()
    t = tag_block(env, "p2")           # from p2: +1 = empty seat, +2 = p0, +3 = p1
    assert not t[0].any()
    assert t[1][B.TAG_NAMES.index("ppo")] == 1 and t[1][-1] == 0
    assert t[2][B.TAG_NAMES.index("dqn")] == 1
    env.reset(seed=1)                  # no options: everyone untagged
    assert not tag_block(env, "p0").any()
    env.reset(seed=1, options={"tags": {"p1": None}, "frozen": {"p1": True}})  # a nameless (random) seat
    t = tag_block(env, "p0")
    assert t[0][:-1].sum() == 0 and t[0][-1] == 1


def test_tags_are_seat_relative():
    env = B.BuckshotMPEnv(n_players=4)
    env.reset(seed=2, options={"tags": {"p0": "ppo", "p1": "dqn", "p2": "nfsp", "p3": "survivor"}})
    for agent in env.seats:
        for off in range(1, B.SEATS):
            other = env._rel(agent, off)
            want = {"p0": "ppo", "p1": "dqn", "p2": "nfsp", "p3": "survivor"}[other]
            assert tag_block(env, agent)[off - 1][B.TAG_NAMES.index(want)] == 1


def test_unknown_tag_is_refused():
    env = B.BuckshotMPEnv(n_players=2)
    with pytest.raises(ValueError, match="unknown tag"):
        env.reset(seed=0, options={"tags": {"p1": "alphazero"}})
    with pytest.raises(ValueError, match="not a player seat"):
        env.reset(seed=0, options={"tags": {"p3": "ppo"}})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
