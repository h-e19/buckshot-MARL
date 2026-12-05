"""Bot tests: contract, legal moves, the heuristic's rules, and that it beats random."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from behavior import random_policy, run_games, summarize  # noqa: E402
from marl.checkpoint import REGISTRY, load_checkpoint, save_checkpoint  # noqa: E402
from marl.policies.bots import HeuristicPolicy  # noqa: E402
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
