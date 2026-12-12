"""Frozen tournaments, openskill ratings and behaviour reports (lane A).

    python -m marl.evaluate [checkpoint ...] [--games 2000] [--players 4] [--seed 0]

The random and heuristic bots always take part; checkpoint folders are added
with load_checkpoint and named after their run (load_players). In code:

    games = tournament([RandomPolicy(), HeuristicPolicy(), ppo], n_games=2000)
    ratings = rate(games)
    print_report(games, ratings)

tournament() plays one game at a time. Each lineup (who sits at the table) is
played in every seat rotation, so seating luck averages out. With more players
than seats, the least-played players are seated next; with fewer, every player
gets at least one seat and the rest are drawn at random. Nobody learns.
"""
import argparse
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from openskill.models import PlackettLuce

import behavior
import buckshot_env as B
import marl.learners.dqn  # noqa: F401  (registers "dqn")
import marl.learners.nfsp  # noqa: F401  (registers "nfsp" so load_checkpoint can rebuild NFSP checkpoints)
import marl.learners.ppo  # noqa: F401  (registers "ppo" so load_checkpoint can rebuild PPO checkpoints)
import marl.learners.rainbow  # noqa: F401  (registers "rainbow")
from marl.checkpoint import load_checkpoint, read_meta
from marl.policies.bots import HeuristicPolicy, RandomPolicy
from marl.types import env_dims


@dataclass
class Game:
    seats: dict           # seat -> policy name
    places: dict          # seat -> finishing place (1 = winner; ties share the average)
    moves: int
    truncated: bool
    events: list          # env.events, for behavior.summarize


def schedule(names, n_games, n_players=4, seed=0):
    """Seatings to play: a list of {seat: name}, whole rotations, at least n_games of them."""
    rng = random.Random(seed)
    seats = [f"p{i}" for i in range(n_players)]
    played = Counter({n: 0 for n in names})
    out = []
    while len(out) < n_games:
        if len(names) >= n_players:
            order = sorted(names, key=lambda n: (played[n], rng.random()))[:n_players]
        else:
            order = list(names) + [rng.choice(names) for _ in range(n_players - len(names))]
        rng.shuffle(order)
        for r in range(n_players):
            seating = dict(zip(seats, order[r:] + order[:r]))
            out.append(seating)
            played.update(seating.values())
    return out


def play(seating, policies, seed, max_steps=500):
    """One game with `seating` ({seat: name}) and `policies` ({name: Policy})."""
    env = B.BuckshotMPEnv(n_players=len(seating), max_steps=max_steps)
    env.reset(seed=seed)
    moves = 0
    for seat in env.agent_iter():
        obs, _, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        actions, _ = policies[seating[seat]].act(obs["observation"][None], obs["action_mask"][None],
                                                 explore=False)
        env.step(int(actions[0]))
        moves += 1
    return Game(dict(seating), dict(env.places), moves, any(env.truncations.values()), env.events)


def tournament(players, n_games=2000, n_players=4, seed=0, max_steps=500):
    """Play frozen `players` (Policy objects, unique names) against each other. Returns [Game]."""
    policies = {p.name: p for p in players}
    assert len(policies) == len(players), "players need unique names"
    was = {n: p.learning for n, p in policies.items()}
    for p in policies.values():
        p.learning = False
    try:
        return [play(s, policies, seed * 1_000_003 + g, max_steps)
                for g, s in enumerate(schedule(list(policies), n_games, n_players, seed))]
    finally:
        for n, p in policies.items():
            p.learning = was[n]


def rate(games, model=None):
    """openskill ratings ({name: rating}) from the games' finishing places, in play order.

    A player holding several seats in one game is rated once per seat and its
    new rating is the average of those."""
    model = model or PlackettLuce()
    ratings = {}
    for g in games:
        seats = list(g.seats)
        for n in g.seats.values():
            ratings.setdefault(n, model.rating(name=n))
        new = model.rate([[ratings[g.seats[s]]] for s in seats], ranks=[g.places[s] for s in seats])
        per = defaultdict(list)
        for s, team in zip(seats, new):
            per[g.seats[s]].append(team[0])
        for n, rs in per.items():
            ratings[n] = model.create_rating([float(np.mean([r.mu for r in rs])),
                                              float(np.mean([r.sigma for r in rs]))], name=n)
    return ratings


def table(games, ratings):
    """One row per player, best first: rating (mu, sigma, ordinal), seats played, win rate, mean place."""
    seats, wins, place = Counter(), Counter(), defaultdict(float)
    for g in games:
        for s, n in g.seats.items():
            seats[n] += 1
            wins[n] += g.places[s] == 1
            place[n] += g.places[s]
    rows = [{"name": n, "mu": r.mu, "sigma": r.sigma, "ordinal": r.ordinal(), "seats": seats[n],
             "win_rate": wins[n] / seats[n], "mean_place": place[n] / seats[n]}
            for n, r in ratings.items()]
    return sorted(rows, key=lambda row: -row["ordinal"])


def print_report(games, ratings, behaviour=True):
    print(f"{len(games)} games, {sum(g.truncated for g in games)} truncated")
    rows = table(games, ratings)
    w = max([16] + [len(r["name"]) for r in rows])
    print(f"  {'player':>{w}}  {'ordinal':>7}  {'mu':>6}  {'sigma':>5}  {'seats':>6}  {'win':>5}  {'place':>5}")
    for r in rows:
        print(f"  {r['name']:>{w}}  {r['ordinal']:7.2f}  {r['mu']:6.2f}  {r['sigma']:5.2f}  "
              f"{r['seats']:>6}  {r['win_rate']:.3f}  {r['mean_place']:5.2f}")
    if behaviour:
        print()
        behavior.print_report(behavior.summarize([g.events for g in games], [g.seats for g in games]))


def load_players(paths, obs_dim, n_actions):
    """Load checkpoint folders as tournament players, each named after its run.

    Policies keep the name they trained under (every self-play PPO is "ppo-self"),
    so names would clash. A checkpoint at <store>/<run>/ckpt/<name>-<moves> is
    called <run>; the same run twice becomes <run>@<moves>.
    """
    def run_of(p):
        parent = os.path.dirname(os.path.normpath(p))
        return os.path.basename(os.path.dirname(parent)) if os.path.basename(parent) == "ckpt"             else os.path.basename(os.path.normpath(p))
    runs = [run_of(p) for p in paths]
    players, taken = [], set()
    for p, run in zip(paths, runs):
        name = run if runs.count(run) == 1 else f"{run}@{read_meta(p)['moves']}"
        base, k = name, 2
        while name in taken:                       # same checkpoint listed twice
            name, k = f"{base}#{k}", k + 1
        taken.add(name)
        pol = load_checkpoint(p, obs_dim, n_actions)
        pol.name = name
        players.append(pol)
    return players


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", nargs="*", help="checkpoint folders to add to the bots")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    players = [RandomPolicy(seed=args.seed), HeuristicPolicy()]
    players += load_players(args.checkpoints, obs_dim, n_actions)
    games = tournament(players, args.games, args.players, args.seed)
    print_report(games, rate(games))


if __name__ == "__main__":
    main()
