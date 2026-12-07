"""Record games for the replay viewer (lane A).

    python -m marl.record PLAYER ... [--games 20] [--seed 0] [--out runs/replay.html]

A PLAYER is a checkpoint folder, a bot ("random", "heuristic"), or either with
a display name in front: "PPO=path/to/ckpt". Seating follows evaluate.schedule,
so every lineup is played in every seat rotation. Nobody explores or learns.

Each game is saved move by move: the table after every move (HP, items, the
shells still in the gun, whose turn) and the env events that move produced.
--out ending in .json writes just the data; .html bakes it into
marl/replay_viewer.html, one file to open in a browser. The viewer can also
open a .json file itself.

At mixed tables each seat gets its tag in the observation, as in training
(runner.seat_tags); with one player in every seat tags stay off.
"""
import argparse
import json
import os

import buckshot_env as B
import marl.learners.dqn  # noqa: F401  (registers "dqn")
import marl.learners.ppo  # noqa: F401  (registers "ppo")
import marl.learners.rainbow  # noqa: F401  (registers "rainbow")
from marl.evaluate import load_players, schedule
from marl.policies.bots import HeuristicPolicy, RandomPolicy
from marl.runner import seat_tags
from marl.types import env_dims

try:
    import marl.learners.nfsp  # noqa: F401  (registers "nfsp" once the NFSP branch is merged)
except ImportError:
    pass

VIEWER = os.path.join(os.path.dirname(__file__), "replay_viewer.html")
BOTS = {"random": lambda seed: RandomPolicy(seed=seed), "heuristic": lambda seed: HeuristicPolicy()}


def load(specs, seed=0):
    """Players from specs ("NAME=PATH", "PATH", "heuristic", ...), each with a unique name."""
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    named = [s.split("=", 1) if "=" in s else (None, s) for s in specs]
    paths = [p for _, p in named if p not in BOTS]
    from_disk = iter(load_players(paths, obs_dim, n_actions))
    players = []
    for name, p in named:
        pol = BOTS[p](seed) if p in BOTS else next(from_disk)
        if name:
            pol.name = name
        players.append(pol)
    names = [p.name for p in players]
    if len(set(names)) != len(names):
        raise ValueError(f"player names must be unique, got {names}; name them with NAME=PATH")
    return players


def snapshot(env):
    """The table as everyone could see it, plus the shells still in the gun (hidden in play)."""
    done = bool(env.events) and env.events[-1]["type"] == "end"
    return {
        "hp": dict(env.hp),
        "items": {s: {B.ITEM_NAMES[k]: int(c) for k, c in enumerate(env.inv[s]) if c} for s in env.seats},
        "jammed": {s: bool(j) for s, j in env.jammed.items()},
        "shells": [int(x) for x in env.shells],
        "live": env.pub_live, "blank": env.pub_blank,
        "sawed": bool(env.sawed), "inverted": bool(env.current_inverted), "cw": env.direction > 0,
        "turn": None if done else env.agent_selection,
    }


def play(seating, policies, seed, max_steps=500):
    """One game as a list of frames: the starting table, then one frame per move."""
    env = B.BuckshotMPEnv(n_players=len(seating), max_steps=max_steps)
    seated = {s: policies[n] for s, n in seating.items()}
    mixed = len({id(p) for p in seated.values()}) > 1
    env.reset(seed=seed, options=seat_tags(seated) if mixed else None)
    frames = [{"events": list(env.events), "table": snapshot(env)}]
    seen = len(env.events)
    for seat in env.agent_iter():
        obs, _, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        actions, _ = seated[seat].act(obs["observation"][None], obs["action_mask"][None], explore=False)
        env.step(int(actions[0]))
        frames.append({"events": env.events[seen:], "table": snapshot(env)})
        seen = len(env.events)
    return {"seats": dict(seating), "hp_start": env.hp_start["p0"], "places": dict(env.places),
            "truncated": any(env.truncations.values()), "frames": frames}


def record(players, n_games=20, seed=0, n_players=4, max_steps=500):
    """Play frozen `players` against each other and return the replay data."""
    policies = {p.name: p for p in players}
    for p in players:
        p.learning = False
    games = [play(s, policies, seed * 1_000_003 + g, max_steps)
             for g, s in enumerate(schedule(list(policies), n_games, n_players, seed))]
    return {
        "env": B.BuckshotMPEnv.metadata["name"],
        "players": [{"name": p.name, "algo": getattr(p, "algo", None) or p.name} for p in players],
        "games": games,
    }


def to_json(data):
    return json.dumps(data, separators=(",", ":"), default=lambda o: o.item())


def write(data, out):
    """Save as .json, or as a viewer page with the games baked in."""
    text = to_json(data)
    if out.endswith(".html"):
        with open(VIEWER, encoding="utf-8") as f:
            page = f.read()
        text = ('<!doctype html>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                + page.replace("__REPLAY_DATA__", text.replace("</", "<\\/")))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("players", nargs="+", help='checkpoint folders or bots, optionally "NAME=..."')
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--players", dest="n_players", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/replay.html")
    args = ap.parse_args()
    data = record(load(args.players, args.seed), args.games, args.seed, args.n_players)
    write(data, args.out)
    frames = sum(len(g["frames"]) for g in data["games"])
    print(f"{len(data['games'])} games, {frames} frames -> {args.out}")


if __name__ == "__main__":
    main()
