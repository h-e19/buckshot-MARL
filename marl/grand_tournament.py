"""All-out tournament: every agent we have (old and new) and every bot, at random 4-player tables.

    python -m marl.grand_tournament --games 60000 --out results/grand_tournament.jsonl
    python results/collect.py      # then gathers every experiment into results/evaluation.jsonl

Each game seats 4 different players drawn at random from PLAYERS. Tags are on, as at a
co-training table: checkpoints are tagged with their algorithm as live (unfrozen) players,
bots with their own tag and frozen. Play is greedy (NFSP samples its average policy).
Reported per player: openskill rating (PlackettLuce, as in marl.evaluate), mean place with
its standard error, win rate. Checkpoint paths are those on branch a/s3-cotrain.
"""
import argparse
import json
import os

import numpy as np
import torch

import buckshot_env as B
from marl.bot_eval import make_bots
from marl.checkpoint import load_checkpoint
from marl.evaluate import Game, rate, table
from marl.runner import Runner
from marl.types import env_dims

C = "runs/lap1-cotrain-balanced-s1/ckpt/"
PLAYERS = {
    # PPO
    "ppo base-s1 30M (109 obs, padded)": "runs/lap1-night-base-s1-v3/ckpt/ppo-self-30000058",
    "ppo base-s2 30M (109 obs, padded)": "runs/lap1-night-base-s2-v3/ckpt/ppo-self-30000063",
    "ppo v3-s1 30M+10M": "runs/lap1-ppo-v3-s1/ckpt/ppo-self-10000028",
    "ppo v3-s2 30M+10M": "runs/lap1-ppo-v3-s2/ckpt/ppo-self-10000006",
    "ppo scratch 8M": "runs/lap1-ppo148-s1/ckpt/ppo-self-8000033",
    "ppo scratch 30M": "runs/lap1-ppo148-s1/ckpt/ppo-self-30000027",
    "ppo cotrain 8M+5M": C + "ppo-5000000",
    # DQN
    "dqn screen 5M": "runs/lap1-dqn-screen-default/ckpt/dqn-self-5000010",
    "dqn default 8M": "runs/lap1-dqn-default-s1-30m/ckpt/dqn-self-8000006",
    "dqn buffer-1m 8M": "runs/lap1-dqn-buffer1m-s1-30m/ckpt/dqn-self-8000007",
    "dqn cotrain 8M+5M": C + "dqn-5000000",
    # NFSP
    "nfsp screen 5M": "runs/lap1-nfsp-screen-default/ckpt/nfsp-self-5000031",
    "nfsp s1 8M": "runs/lap1-nfsp-s1/ckpt/nfsp-self-8000009",
    "nfsp s2 8M": "runs/lap1-nfsp-s2/ckpt/nfsp-self-8000007",
    "nfsp cotrain 8M+5M": C + "nfsp-5000000",
}
BOTS = ["heuristic_plus", "tit_for_tat", "bully", "kingslayer", "survivor", "heuristic", "random"]


def family(name):
    return name.split()[0] if name.split()[0] in ("ppo", "dqn", "nfsp") else "bot"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="results/grand_tournament.jsonl")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    players = []
    for label, path in PLAYERS.items():
        p = load_checkpoint(path, obs_dim, n_actions)
        p.name, p.learning = label, True  # tagged as a live player; nothing is trained
        players.append(p)
    bots = make_bots([b for b in BOTS if b != "random"]) + make_bots(["random"])
    players += bots
    rng = np.random.default_rng(args.seed)

    def seat(seats):
        pick = rng.choice(len(players), size=len(seats), replace=False)
        return {s: players[i] for s, i in zip(seats, pick)}

    r = Runner(players, n_games=128, explore=False, seed=args.seed, seater=seat)
    results = []
    while len(results) < args.games:
        r.step()
        results += r.pop_results()
        if len(results) % 5000 < 128:
            print(f"{len(results)} games", flush=True)
    games = [Game(seats=g.seats, places=g.places, moves=g.moves, truncated=g.truncated, events=[])
             for g in results[:args.games]]
    rows = table(games, rate(games))
    places = {}
    for g in games:
        for s, n in g.seats.items():
            places.setdefault(n, []).append(g.places[s])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for rank, row in enumerate(rows, 1):
            row.update(experiment="15 grand tournament", rank=rank, family=family(row["name"]),
                       path=PLAYERS.get(row["name"], "bot"), games_total=len(games),
                       se_place=float(np.std(places[row["name"]]) / np.sqrt(len(places[row["name"]]))))
            f.write(json.dumps(row) + "\n")
    print(f"\n{'#':>3} {'player':<36}{'rating':>8}{'place':>8}{'±':>6}{'win':>7}{'seats':>7}")
    for rank, row in enumerate(rows, 1):
        print(f"{rank:>3} {row['name']:<36}{row['ordinal']:8.2f}{row['mean_place']:8.3f}{row['se_place']:6.3f}"
              f"{row['win_rate']:7.3f}{row['seats']:7d}")


if __name__ == "__main__":
    main()
