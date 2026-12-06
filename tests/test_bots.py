"""Bot tests: contract, legal moves, the heuristic's rules, that it beats random, and tit-for-tat."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from behavior import random_policy, run_games, summarize  # noqa: E402
from marl.checkpoint import REGISTRY, load_checkpoint, save_checkpoint  # noqa: E402
from marl.policies.bots import HeuristicPolicy, TitForTatPolicy  # noqa: E402
from marl.runner import seat_tags  # noqa: E402
from marl.types import Policy, env_dims  # noqa: E402


def heuristic_fn(obs, mask, rng, pol=HeuristicPolicy()):
    return pol.act(obs[None], mask[None])[0][0]


def table(n=4, seed=0):
    """A table with no items, everyone on 4 HP, p0 to act."""
    env = B.BuckshotMPEnv(n_players=n)
    env.reset(seed=seed)
    env.agent_selection = "p0"
    for s in env.possible_agents:
        env.inv[s][:] = 0
        env.hp[s] = env.hp_start[s] = 4
    return env


def move(env, pol=HeuristicPolicy()):
    o = env.observe(env.agent_selection)
    return int(pol.act(o["observation"][None], o["action_mask"][None])[0][0])


def test_contract_and_registry():
    assert isinstance(HeuristicPolicy(), Policy)
    assert REGISTRY["heuristic"] is HeuristicPolicy


def test_checkpoint_roundtrip(tmp_path):
    path = save_checkpoint(HeuristicPolicy(name="h1"), str(tmp_path), "run", 0,
                           *env_dims(B.BuckshotMPEnv()))
    back = load_checkpoint(path)
    assert isinstance(back, HeuristicPolicy) and back.name == "h1"


def test_p_live_matches_env():
    for g in range(30):
        env = B.BuckshotMPEnv(n_players=4)
        env.reset(seed=g)
        rng = np.random.default_rng(g)
        for agent in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            if term or trunc:
                env.step(None)
                continue
            assert np.isclose(HeuristicPolicy.p_live(obs["observation"]), env._chamber_p_live(agent))
            env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))


def test_always_legal():
    for n in (2, 3, 4):
        run_games({"heuristic": heuristic_fn, "random": random_policy}, 100, n_players=n, seed=3)


def test_sure_blank_shoots_self():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [0, 0], 0, 2
    assert move(env) == 0


def test_sure_live_saws_then_shoots_weakest():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    env.inv["p0"][B.SAW] = 1
    env.hp["p2"] = 2                   # weakest opponent, at offset +2
    saw = env.A_ITEM + B.UNTARGETED.index(B.SAW)
    assert move(env) == saw
    env.step(saw)
    assert move(env) == 2


def test_unsure_looks_first_then_follows_the_odds():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [0, 1, 0], 1, 2
    env.inv["p0"][B.GLASS] = 1
    assert move(env) == env.A_ITEM + B.UNTARGETED.index(B.GLASS)
    env.inv["p0"][B.GLASS] = 0
    assert move(env) == 0              # 1/3 live: shoot self
    env.pub_live, env.pub_blank = 2, 1
    assert move(env) == 1              # 2/3 live: shoot an opponent (all on 4 HP -> nearest)


def test_beats_random():
    for n, share in ((2, 0.8), (4, 0.3)):
        games, labels = run_games({"heuristic": heuristic_fn, "random": random_policy},
                                  300, n_players=n, seed=0)
        assert summarize(games, labels)["agents"]["heuristic"]["win_rate"] > share


def tft_fn(obs, mask, rng, pol=TitForTatPolicy()):
    return pol.act(obs[None], mask[None])[0][0]


def test_tit_for_tat_registered_and_tagged():
    assert isinstance(TitForTatPolicy(), Policy)
    assert REGISTRY["tit_for_tat"] is TitForTatPolicy and TitForTatPolicy.algo == "tit_for_tat"
    assert HeuristicPolicy.algo == "heuristic"
    env = B.BuckshotMPEnv()
    env.reset(seed=0, options=seat_tags({"p0": TitForTatPolicy(), "p1": HeuristicPolicy(),
                                         "p2": HeuristicPolicy(), "p3": HeuristicPolicy()}))
    obs = env.observe("p3")["observation"]
    assert len(obs) == B.OBS_LEN       # took a spare slot, so the size is unchanged
    tag = obs[B.OBS_V2 + B.MEMORY_OBS:][:B.TAG_PER_SEAT]  # p0 is +1 from p3
    assert tag[B.TAG_NAMES.index("tit_for_tat")] == 1 and tag[-1] == 1


def test_tit_for_tat_shoots_back():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    env.hp["p2"] = 2                   # the heuristic's pick: weakest opponent, at +2
    tft = TitForTatPolicy()
    assert move(env, tft) == move(env) == 2                      # nobody has shot at it yet
    env.memory["p0"]["p3"][B.MEM_SHOT_ME] = 2                    # p3 shot at it twice this game
    env.memory["p0"]["p1"][B.MEM_SHOT_ME] = 1
    assert move(env, tft) == 3
    env.recent["p0"]["p1"][B.SHOT_ME] = 1                        # p1 shot at it since its last turn
    assert move(env, tft) == 1
    env.hp["p1"] = 0                                             # dead attackers are skipped
    assert move(env, tft) == 3


def test_tit_for_tat_retaliates_in_play():
    tft, shots = TitForTatPolicy(), 0
    for g in range(40):                # every shot at an opponent goes to a recent attacker, if any
        env = B.BuckshotMPEnv(n_players=4)
        env.reset(seed=g)
        for agent in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            if term or trunc:
                env.step(None)
                continue
            a = move(env, tft)
            hit_by = [off for off in range(1, 4)
                      if obs["action_mask"][off] and env.recent[agent][env._rel(agent, off)][B.SHOT_ME]]
            if 1 <= a < 4 and hit_by:
                assert a in hit_by
                shots += 1
            env.step(a)
    assert shots > 100
    games, labels = run_games({"tft": tft_fn, "random": random_policy}, 300, n_players=4, seed=0)
    assert summarize(games, labels)["agents"]["tft"]["win_rate"] > 0.3  # still beats random
