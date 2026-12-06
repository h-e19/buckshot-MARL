"""Evaluation tests: balanced schedules, frozen play, ratings that follow places."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from marl.checkpoint import save_checkpoint  # noqa: E402
from marl.evaluate import Game, load_players, rate, schedule, table, tournament  # noqa: E402
from marl.learners.ppo import PPOPolicy  # noqa: E402
from marl.policies.bots import HeuristicPolicy, RandomPolicy  # noqa: E402
from marl.types import env_dims  # noqa: E402


def test_schedule_rotates_every_lineup_through_every_seat():
    for names, n in ((["a", "b"], 4), (["a", "b", "c", "d", "e", "f"], 4), (["a", "b", "c"], 3)):
        out = schedule(names, 50, n_players=n, seed=1)
        assert len(out) % n == 0 and len(out) >= 50
        for i in range(0, len(out), n):
            block = out[i:i + n]
            assert all(Counter(s.values()) == Counter(block[0].values()) for s in block)
            for seat in block[0]:                  # each seat sees each copy once per block
                assert Counter(s[seat] for s in block) == Counter(block[0].values())


def test_schedule_seats_everyone_fairly():
    fewer = schedule(["a", "b"], 40, n_players=4)
    assert all(set(s.values()) == {"a", "b"} for s in fewer)  # both at every table
    more = Counter(n for s in schedule(list("abcdef"), 600, n_players=4) for n in s.values())
    assert max(more.values()) - min(more.values()) <= 4


def test_tournament_is_frozen_and_restores_learning():
    ppo = PPOPolicy("ppo", *env_dims(B.BuckshotMPEnv()), hidden=[16, 16])
    ppo.learning = True
    games = tournament([ppo, HeuristicPolicy(), RandomPolicy()], n_games=12, n_players=3)
    assert ppo.learning is True
    assert len(games) == 12 and all(isinstance(g, Game) for g in games)
    for g in games:
        assert sorted(g.places) == sorted(g.seats) and g.events[-1]["type"] == "end"


def test_ratings_follow_places_and_ties():
    def game(places):
        return Game({s: s.upper() for s in places}, places, 10, False, [])
    ratings = rate([game({"a": 1, "b": 2, "c": 3})] * 20)
    assert ratings["A"].mu > ratings["B"].mu > ratings["C"].mu
    tied = rate([game({"a": 1, "b": 2.5, "c": 2.5})] * 20)
    assert abs(tied["B"].mu - tied["C"].mu) < 1e-9


def test_heuristic_out_rates_random():
    games = tournament([RandomPolicy(seed=0), HeuristicPolicy()], n_games=400, n_players=4)
    best = table(games, rate(games))[0]
    assert best["name"] == "heuristic" and best["win_rate"] > 0.3


def test_checkpoints_are_named_after_their_run(tmp_path):
    """Self-play checkpoints all train as "ppo-self": load_players must tell them apart."""
    dims = env_dims(B.BuckshotMPEnv())
    paths = [save_checkpoint(PPOPolicy("ppo-self", *dims, hidden=[8, 8]), str(tmp_path), f"{run}/ckpt", moves, *dims)
             for run, moves in (("seed0", 100), ("seed1", 100), ("seed1", 200))]
    players = load_players(paths + paths[:1], *dims)
    assert [p.name for p in players] == ["seed0@100", "seed1@100", "seed1@200", "seed0@100#2"]
    assert len(tournament(players, n_games=4, n_players=4)) == 4  # unique names: plays
    assert [p.name for p in load_players(paths[:2], *dims)] == ["seed0", "seed1"]  # runs once each
