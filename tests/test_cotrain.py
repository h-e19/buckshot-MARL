"""Co-training loop, league learner weights, the personality bots and the bot evaluation."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import buckshot_env as B  # noqa: E402
from marl import bot_eval, cotrain  # noqa: E402
from marl.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from marl.league import League  # noqa: E402
from marl.policies.bots import (BullyPolicy, HeuristicPlusPolicy, KingslayerPolicy,  # noqa: E402
                                RandomPolicy, SurvivorPolicy, TitForTatPolicy)
from marl.runner import Runner  # noqa: E402
from marl.train import make_agent  # noqa: E402
from marl.types import env_dims  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS, ACT = env_dims(B.BuckshotMPEnv())


# ---------------------------------------------------------------- balancing
def test_balance_weights_favour_the_one_behind_and_bench_finished():
    w = cotrain.balance_weights([1_000_000, 1_200_000, 1_400_000], budget=5_000_000, chunk=200_000)
    assert w[0] > w[1] > w[2] > 0
    assert np.isclose(w[0], 2.0) and np.isclose(w[1], 1.0)
    w = cotrain.balance_weights([5_000_000, 4_000_000, 4_000_000], budget=5_000_000, chunk=200_000)
    assert w[0] == 0 and w[1] > 0 and w[2] > 0
    w = cotrain.balance_weights([0, 10_000_000], budget=20_000_000, chunk=200_000)
    assert w[1] == pytest.approx(0.1)  # floored, never shut out before its budget


def test_league_learner_weights():
    a, b = RandomPolicy(name="a"), RandomPolicy(name="b")
    for p in (a, b):
        p.learning = True
    league = League([a, b], latest=1.0, past=0.0, bot=0.0, seed=0)
    league.learner_weights = [1.0, 0.0]
    seated = [p.name for _ in range(200) for p in league.seat(["p0", "p1", "p2", "p3"]).values()]
    assert set(seated) == {"a"}
    league.learner_weights = [1.0, 1.0]
    seated = [p.name for _ in range(200) for p in league.seat(["p0", "p1", "p2", "p3"]).values()]
    assert 0.4 < seated.count("a") / len(seated) < 0.6
    league.learner_weights = [1.0]
    with pytest.raises(ValueError):
        league.seat(["p0", "p1", "p2", "p3"])


# ------------------------------------------------------------ build_learner
def _ckpt(tmp_path, algo):
    pol, _ = make_agent(algo, f"{algo}-src", OBS, ACT, {}, seed=5)
    with torch.no_grad():
        for net in (pol.net, getattr(pol, "avg_net", None)):
            if net is not None:
                for prm in net.parameters():
                    prm.add_(torch.randn_like(prm))
    return pol, save_checkpoint(pol, str(tmp_path), "", 1, OBS, ACT)


@pytest.mark.parametrize("algo", ["ppo", "dqn", "nfsp"])
def test_build_learner_starts_every_network_from_the_checkpoint(tmp_path, algo):
    src, path = _ckpt(tmp_path, algo)
    pol, learner, settings = cotrain.build_learner(
        {"name": algo, "algo": algo, "init_from": path, "eps_start": 0.05}, {algo: {"lr": 1e-4}}, OBS, ACT, seed=0)
    assert pol.name == algo and pol.learning
    same = lambda x, y: all(torch.equal(p, q) for p, q in zip(x.state_dict().values(), y.state_dict().values()))
    assert same(pol.net, src.net)
    if algo == "nfsp":
        assert same(pol.avg_net, src.avg_net)  # the policy it plays at eval and when frozen
        assert same(learner.br.target, src.net)
    if algo == "dqn":
        assert same(learner.target, src.net)
    if algo != "ppo":
        assert settings["eps_start"] == 0.05 and pol.epsilon == 0.05  # per-learner override applied


def test_build_learner_rejects_wrong_algo(tmp_path):
    _, path = _ckpt(tmp_path, "dqn")
    with pytest.raises(ValueError):
        cotrain.build_learner({"name": "x", "algo": "nfsp", "init_from": path}, {}, OBS, ACT, seed=0)


# ------------------------------------------------------------- end to end
def test_cotrain_runs_with_equal_budgets(tmp_path, monkeypatch):
    budget = 6_000
    os.chdir(ROOT)
    real = cotrain.load_config

    def from_scratch(*a):  # the starting checkpoints live on checkpoint branches, not main
        cfg = real(*a)
        for spec in cfg["learner"]:
            spec.pop("init_from", None)
        return cfg
    monkeypatch.setattr(cotrain, "load_config", from_scratch)
    cotrain.main(["configs/cotrain_balanced.toml", "--set", f"run.store={json.dumps(str(tmp_path))}",
                  "run.name=t", f"run.moves_per_learner={budget}", "run.eval_every=4000",
                  "run.checkpoint_every=4000", "run.eval_games=8", "run.mixed_games=80", "run.threads=1",
                  "env.n_games=16", "league.snapshot_every=1500", "league.balance_chunk=500",
                  "ppo.rollout=1024", "ppo.minibatch=256", "dqn.warmup=500", "dqn.learn_every=512",
                  "nfsp.warmup=500", "nfsp.learn_every=512", "nfsp.avg_warmup=100"])
    out = tmp_path / "t"
    assert (out / "DONE").exists()
    rows = [json.loads(line) for line in open(out / "log.jsonl", encoding="utf-8")]
    last = rows[-1]
    assert all(last[f"{n}/moves"] == budget for n in ("ppo", "dqn", "nfsp"))
    assert {"ppo/mixed/place", "dqn/eval/win_rate_vs_random", "nfsp/mixed/grudge"} <= set(last)
    assert any(k.startswith("ppo/mixed/aim/") for k in last)
    assert any("ppo/train/policy_loss" in r for r in rows)
    assert any("dqn/train/loss" in r for r in rows) and any("nfsp/train/sl/loss" in r for r in rows)
    ck = os.listdir(out / "ckpt")
    for n in ("ppo", "dqn", "nfsp"):
        assert f"{n}-{budget}" in ck
        load_checkpoint(str(out / "ckpt" / f"{n}-{budget}"), OBS, ACT)
    # and the bot evaluation reads the run folder: newest checkpoint per learner
    paths = bot_eval.candidates([str(out)])
    assert sorted(os.path.basename(p) for p in paths) == sorted(f"{n}-{budget}" for n in ("dqn", "nfsp", "ppo"))


def test_runner_keeps_events_only_when_asked():
    pols = [RandomPolicy(name=f"r{i}", seed=i) for i in range(4)]
    for log_events in (False, True):
        r = Runner(pols, n_games=4, seed=0, log_events=log_events)
        res = []
        while not res:
            r.step()
            res = r.pop_results()
        assert (res[0].events is not None) == log_events
        if log_events:
            assert any(e["type"] == "action" for e in res[0].events)


# ------------------------------------------------------------ bots
@pytest.mark.parametrize("cls,tag", [(BullyPolicy, "bully"), (KingslayerPolicy, "kingslayer"),
                                     (SurvivorPolicy, "survivor"), (TitForTatPolicy, "tit_for_tat")])
def test_personality_bots_registered_tagged_and_roundtrip(tmp_path, cls, tag):
    pol = cls()
    assert pol.algo == tag and pol.tag == tag and tag in B.TAG_NAMES
    path = save_checkpoint(pol, str(tmp_path), "", 0, OBS, ACT)
    back = load_checkpoint(path, OBS, ACT)
    assert type(back) is cls and back.params == pol.params


def test_bully_and_kingslayer_pick_opposite_ends():
    """Over many real decisions, bully shoots the lowest-HP opponent more and kingslayer the leader more."""
    res = {}
    for cls in (BullyPolicy, KingslayerPolicy):
        bots = League.from_config({"bots": ["heuristic_plus", "tit_for_tat", "heuristic"]}, [object()]).bots
        me = cls()
        rng = np.random.default_rng(0)

        def seat(seats):
            return {s: me if s == seats[0] else bots[int(rng.integers(len(bots)))] for s in seats}

        r = Runner([me], n_games=32, explore=False, seed=1, log_events=True, seater=seat)
        out = []
        while len(out) < 300:
            r.step()
            out += r.pop_results()
        res[cls.__name__] = bot_eval.behaviour(out[:300], me.name)
    assert res["BullyPolicy"]["weakest_targeting"] > res["KingslayerPolicy"]["weakest_targeting"]
    assert res["KingslayerPolicy"]["leader_targeting"] > res["BullyPolicy"]["leader_targeting"]
    assert res["BullyPolicy"]["weakest_targeting"] > 1.3 and res["KingslayerPolicy"]["leader_targeting"] > 1.1  # kills come first, which pulls it down


def test_personality_bots_always_legal():
    pols = [BullyPolicy(), KingslayerPolicy(), SurvivorPolicy(), TitForTatPolicy()]
    r = Runner(pols, n_games=16, seed=3)
    for _ in range(400):
        for g in range(len(r.envs)):
            seat = r.waiting[g]
            p = r.pending[g][seat]
            a, _ = r.seating[g][seat].act(p.obs[None], p.mask[None])
            assert p.mask[a[0]]
        r.step()


# ------------------------------------------------------------ bot_eval
def test_bot_eval_reports_every_bot_kind(tmp_path):
    pol, path = _ckpt(tmp_path, "dqn")
    bots = League.from_config({"bots": bot_eval.DEFAULT_BOTS}, [object()]).bots
    row = bot_eval.evaluate(path, bots, n_games=120, seed=0)
    assert row["games"] == 120 and 1 <= row["mean_place"] <= 4
    assert set(row["aim"]) == set(bot_eval.DEFAULT_BOTS)
    for metric in ("grudge", "retaliation"):
        for v, n in row[metric].values():
            assert v >= 0 and n > 0


def test_random_seats_show_only_the_frozen_bit():
    """Slot 4 went to survivor: a random seat carries no name, but still its frozen bit."""
    from marl.runner import seat_tags
    env = B.BuckshotMPEnv()
    env.reset(seed=0, options=seat_tags({"p0": RandomPolicy(), "p1": SurvivorPolicy(),
                                         "p2": RandomPolicy(name="r2"), "p3": RandomPolicy(name="r3")}))
    tags = env.observe("p3")["observation"][B.OBS_V2 + B.MEMORY_OBS:]
    p0, p1 = tags[:B.TAG_PER_SEAT], tags[B.TAG_PER_SEAT:2 * B.TAG_PER_SEAT]   # +1 and +2 from p3
    assert p0[:-1].sum() == 0 and p0[-1] == 1
    assert p1[B.TAG_NAMES.index("survivor")] == 1 and p1[-1] == 1


@pytest.mark.parametrize("hide", ["none", "name", "all"])
def test_bot_eval_hides_tags(hide):
    from marl.runner import seat_tags
    bots = bot_eval.make_bots(["tit_for_tat", "grudger"], hide)
    opts = seat_tags({"p0": bots[0], "p1": bots[1]})
    assert opts["tags"]["p0"] == (None if hide != "none" else "tit_for_tat")
    assert opts["tags"]["p1"] is None                      # held-out bots are always untagged
    assert opts["frozen"]["p0"] == (hide != "all") and opts["frozen"]["p1"] == (hide != "all")
    assert bot_eval.make_bots(["tit_for_tat"])[0].tag == "tit_for_tat"  # fresh bots: hiding didn't leak
