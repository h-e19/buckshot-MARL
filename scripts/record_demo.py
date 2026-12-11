"""Record the demo replay: the co-trained agents at one table, the most interesting games kept.

    python scripts/record_demo.py                      # writes docs/demo_replay.html
    python scripts/record_demo.py --ckpt path/to/lap1-cotrain-balanced-s1/ckpt --games 400 --keep 12

Every table seats the three co-trained learners at 5M (PPO, DQN, NFSP; branch a/s3-cotrain has the
checkpoints) and one of the five training bots, in every seat rotation, tagged as at the co-training
table. Play is deterministic: PPO and DQN take their best action, NFSP the argmax of its average
policy, and the bots have no randomness, so a game depends only on its deal (the seed) and replays
the same way every time.

Each game gets an "interest" score (lead changes, comebacks, kills, items, steals and jams, a close
finish), and the best --keep games, at most --per-bot per bot, are baked into the viewer page.
Open docs/demo_replay.html in a browser to watch them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marl.record import load, play, write  # noqa: E402

BOTS = ["heuristic_plus", "tit_for_tat", "bully", "kingslayer", "survivor"]
LEARNERS = ["PPO=ppo-5000000", "DQN=dqn-5000000", "NFSP=nfsp-5000000"]


def interest(game, learners):
    """A score for how much there is to watch in a game, and its parts."""
    hp_lead, changes, kills, items, steals, jams, self_blanks, lowest = None, 0, 0, 0, 0, 0, 0, {}
    winner = next((s for s, p in game["places"].items() if p == 1), None)
    for f in game["frames"]:
        hp = f["table"]["hp"]
        alive = {s: h for s, h in hp.items() if h > 0}
        if alive:
            top = max(alive.values())
            lead = frozenset(s for s, h in alive.items() if h == top)
            if hp_lead is not None and len(lead) == 1 and lead != hp_lead:
                changes += 1
            if len(lead) == 1:
                hp_lead = lead
            low = min(alive.values())
            for s, h in alive.items():
                lowest[s] = lowest.get(s, False) or (h == low and len(alive) >= 3 and h < game["hp_start"])
        for e in f["events"]:
            if e.get("type") != "action":
                continue
            kills += bool(e.get("killed"))
            items += e.get("kind") == "item"
            steals += e.get("kind") in ("steal", "steal_jam")
            jams += e.get("kind") in ("jam", "steal_jam")
            self_blanks += e.get("kind") == "shoot" and e["target"] == e["actor"] and e["shell"] == "blank"
    final_hp = game["frames"][-1]["table"]["hp"].get(winner, 0) if winner else 0
    comeback = bool(winner and lowest.get(winner))
    learner_win = bool(winner and game["seats"][winner] in learners)
    parts = dict(lead_changes=changes, comeback=comeback, close_finish=final_hp == 1, kills=kills,
                 items=items, steals=steals, jams=jams, self_blanks=self_blanks, learner_win=learner_win,
                 moves=len(game["frames"]) - 1)
    score = (2.0 * changes + 4.0 * comeback + 3.0 * (final_hp == 1) + 0.25 * items + 1.0 * steals
             + 1.0 * jams + 0.5 * self_blanks + 2.0 * learner_win - 0.02 * max(0, parts["moves"] - 80))
    return score, parts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="runs/lap1-cotrain-balanced-s1/ckpt",
                    help="folder with ppo-5000000, dqn-5000000, nfsp-5000000 (branch a/s3-cotrain)")
    ap.add_argument("--games", type=int, default=400, help="games to play before choosing (rounded to whole rotations)")
    ap.add_argument("--keep", type=int, default=12)
    ap.add_argument("--per-bot", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/demo_replay.html")
    args = ap.parse_args(argv)

    specs = [f"{n}={os.path.join(args.ckpt, d)}" for n, d in (s.split("=") for s in LEARNERS)]
    players = load(specs + BOTS, args.seed, live=True)
    for p in players:
        p.learning = False
        if getattr(p, "algo", None) == "nfsp":
            p.eval_mode = "argmax"   # deterministic: the average policy's best action
    policies = {p.name: p for p in players}
    learners = [p.name for p in players[:3]]

    games, deal = [], 0
    while len(games) < args.games:
        for bot in BOTS:                                 # each bot in turn, every seat rotation
            order = learners + [bot]
            for r in range(4):
                seating = {f"p{i}": n for i, n in enumerate(order[r:] + order[:r])}
                g = play(seating, policies, args.seed * 1_000_003 + deal)
                score, parts = interest(g, learners)
                games.append((score, deal, bot, g, parts))
            deal += 1

    games.sort(key=lambda x: -x[0])
    kept, per = [], {b: 0 for b in BOTS}
    for score, d, bot, g, parts in games:
        if len(kept) < args.keep and per[bot] < args.per_bot:
            kept.append((score, d, bot, g, parts))
            per[bot] += 1
    for score, d, bot, g, parts in kept:
        winner = next(g["seats"][s] for s, p in g["places"].items() if p == 1)
        print(f"score {score:5.1f}  deal {d:3d}  vs {bot:<14} winner {winner:<14} {parts}")

    import buckshot_env as B
    data = {"env": B.BuckshotMPEnv.metadata["name"],
            "players": [{"name": p.name, "algo": getattr(p, "algo", None) or p.name} for p in players],
            "games": [g for *_, g, _ in kept]}
    write(data, args.out)
    print(f"{len(games)} games played, {len(kept)} kept -> {args.out}")


if __name__ == "__main__":
    main()
