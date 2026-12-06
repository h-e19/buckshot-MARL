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


# --- heuristic_plus

from marl.policies.bots import PLUS_DEFAULTS, HeuristicPlusPolicy  # noqa: E402


def item(env, k):
    return env.A_ITEM + B.UNTARGETED.index(k)


def steal(env, k, off):
    return env.A_STEAL + (off - 1) * len(B.STEALABLE) + B.STEALABLE.index(k)


def test_plus_contract_tag_and_roundtrip(tmp_path):
    pol = HeuristicPlusPolicy(name="hp1", jam="next")
    assert isinstance(pol, Policy) and REGISTRY["heuristic_plus"] is HeuristicPlusPolicy
    assert pol.tag == "heuristic" and pol.tag in B.TAG_NAMES  # takes the heuristic's tag slot
    back = load_checkpoint(save_checkpoint(pol, str(tmp_path), "run", 0, *env_dims(B.BuckshotMPEnv())))
    assert isinstance(back, HeuristicPlusPolicy) and back.name == "hp1" and back.params == pol.params


def test_plus_always_legal_with_every_option():
    every = dict(jam="next", jam_when="always", remote="away", target="threat", steal_beer=True,
                 invert_below=0.5, saw_from=0.5)
    for params in ({}, every):
        pol = HeuristicPlusPolicy(**params)
        fn = lambda o, m, rng, p=pol: p.act(o[None], m[None])[0][0]  # noqa: E731
        for n in (2, 3, 4):
            run_games({"plus": fn, "random": random_policy}, 60, n_players=n, seed=2)


def test_plus_takes_the_kill_and_saws_only_when_it_makes_one():
    pol = HeuristicPlusPolicy()
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    env.inv["p0"][B.SAW] = 1
    env.hp["p3"] = 1                       # killable without the saw: keep the saw
    assert move(env, pol) == 3
    env.hp["p3"], env.hp["p1"] = 4, 2      # a saw turns +1 into a kill
    assert move(env, pol) == item(env, B.SAW)
    env.step(item(env, B.SAW))
    assert move(env, pol) == 1


def test_plus_racks_with_beer_instead_of_risking_itself():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [0, 1, 0], 1, 2   # 1/3 live
    env.inv["p0"][B.BEER] = 1
    assert move(env, HeuristicPlusPolicy(beer_from=0.25, beer_to=0.5)) == item(env, B.BEER)
    assert move(env, HeuristicPlusPolicy(beer_from=1.0, beer_to=1.0, self_below=0.5)) == 0
    assert move(env, HeuristicPlusPolicy(beer_from=1.0, beer_to=1.0, self_below=0.2)) in (1, 2, 3)


def test_plus_jams_its_target_before_shooting():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    env.inv["p0"][B.JAMMER] = 1
    env.hp["p2"] = 3                                            # weakest: the target
    assert move(env, HeuristicPlusPolicy(jam="target")) == env.A_JAM + 1
    env.step(env.A_JAM + 1)
    assert move(env, HeuristicPlusPolicy(jam="target")) == 2
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    env.inv["p0"][B.JAMMER] = 1
    env.hp["p2"] = 1                                            # a sure kill needs no jam
    assert move(env, HeuristicPlusPolicy(jam="target")) == 2


def test_plus_prefers_targets_that_act_late():
    env = table()                                               # all on 4 HP, clockwise: +1 acts next
    env.shells, env.pub_live, env.pub_blank = [1, 1], 2, 0
    assert move(env, HeuristicPlusPolicy(jam="none")) == 3      # +3 acts last
    env.direction = -1                                          # counter-clockwise: +1 acts last
    assert move(env, HeuristicPlusPolicy(jam="none")) == 1


def test_plus_skips_a_phone_that_cannot_reveal_anything():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [0, 1], 1, 1      # 2 shells: the phone shows nothing
    env.inv["p0"][B.PHONE] = 1
    assert move(env, HeuristicPlusPolicy(beer_from=1.0, beer_to=1.0)) != item(env, B.PHONE)
    env.shells, env.pub_live, env.pub_blank = [0, 1, 0, 1], 2, 2
    assert move(env, HeuristicPlusPolicy(jam="none")) == item(env, B.PHONE)


def test_plus_steals_what_it_needs():
    pol = HeuristicPlusPolicy(steal_cigs=True, steal_inverter=True)
    env = table()
    env.shells, env.pub_live, env.pub_blank = [0, 0], 0, 2      # sure blank
    env.inv["p0"][B.ADREN] = 1
    env.inv["p2"][B.INVERT] = 1
    assert move(env, pol) == steal(env, B.INVERT, 2)            # blank -> live, then shoot
    env.hp["p0"] = 2
    env.inv["p1"][B.CIGS] = 1
    assert move(env, pol) == steal(env, B.CIGS, 1)              # healing comes first


def test_plus_never_wastes_a_saw():
    env = table()
    env.shells, env.pub_live, env.pub_blank = [1, 0], 1, 1
    env.inv["p0"][B.SAW] = 1
    env.step(item(env, B.SAW))                                  # sawed: must not shoot itself
    assert move(env, HeuristicPlusPolicy()) in (1, 2, 3)


def test_plus_settings_are_checked():
    assert set(PLUS_DEFAULTS) == set(HeuristicPlusPolicy().params)
    try:
        HeuristicPlusPolicy(self_belw=0.3)
    except ValueError:
        pass
    else:
        raise AssertionError("a misspelt setting must fail")
