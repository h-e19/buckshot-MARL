"""Behaviour against rule bots, before and after co-training.

    python -m marl.bot_eval --label before runs/lap1-ppo148-s1/ckpt/ppo-self-8000033 \\
        runs/lap1-dqn-default-s1-30m/ckpt/dqn-self-8000006 runs/lap1-nfsp-s1/ckpt/nfsp-self-8000009
    python -m marl.bot_eval --label after runs/lap1-cotrain-balanced-s1      # a co-training run: its last
                                                                             # checkpoint of every learner

Each candidate plays `--games` games in one seat against 3 bots drawn from `--bots` (with
replacement, so some tables hold two of one kind). Every candidate meets the same tables:
same bots in the same seats, same deals. Seats are tagged as at a co-training table (the
candidate as a learner, the bots frozen) and play is greedy (NFSP samples its average policy).

Per candidate, split by the bot kind it is facing (1.0 = chance, i.e. no preference):
  aim          share of its shots at opponents that go to that kind / that kind's share of seats
  grudge       when one seat of that kind has shot it strictly more than any other this game:
               how often it shoots that seat
  retaliation  when exactly one seat (of that kind) shot it since its last turn: how often it
               shoots that seat first
plus mean place, win rate, and leader / weakest targeting as in behavior.py.
Results are appended to --out (JSON lines), so a "before" and an "after" sit in one file.

Two checks of what the agents learned from, behaviour or name tag:
  --hide-tags name   the bots' seats show no name, only the frozen bit
  --hide-tags all    the bots' seats show nothing at all (all 9 tag inputs 0)
  Held-out bots (HELD_OUT, e.g. --bots grudger opportunist heuristic) were never in training
  and always play untagged: a reply that carries over to them was learned from behaviour.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch

import buckshot_env as B
import marl.learners.dqn  # noqa: F401  (registers the algos so checkpoints load)
import marl.learners.nfsp  # noqa: F401
import marl.learners.ppo  # noqa: F401
import marl.learners.rainbow  # noqa: F401
from marl.checkpoint import META, load_checkpoint
from marl.league import League
from marl.runner import Runner
from marl.types import env_dims

DEFAULT_BOTS = ["heuristic_plus", "tit_for_tat", "bully", "kingslayer", "survivor"]


def _held_out():
    """Evaluation-only bots: personalities no learner trains against. Always shown untagged."""
    from marl.policies.bots import HeuristicPlusPolicy, HeuristicPolicy
    return {
        # holds a grudge all game: shoots whoever has shot at it most (tit_for_tat answers the last attacker)
        "grudger": lambda: HeuristicPlusPolicy(name="grudger", target="hostile"),
        # finishes the weak on a sure shell, otherwise goes after whoever has been hostile
        "opportunist": lambda: HeuristicPlusPolicy(name="opportunist", target="mixed"),
        # the first rule bot: no item stealing, no jamming, weakest-first
        "heuristic": lambda: HeuristicPolicy(),
    }


HELD_OUT = sorted(_held_out())


def make_bots(names, hide_tags="none"):
    """Bots by name (training bots via the league, held-out ones from _held_out), tags hidden as asked."""
    held = _held_out()
    bots = [held[n]() if n in held else League.from_config({"bots": [n]}, [object()]).bots[0] for n in names]
    for b in bots:
        if b.name in held or hide_tags in ("name", "all"):
            b.tag = None            # no name in the observation
        if hide_tags == "all":
            b.frozen_tag = False    # and no frozen bit either
    return bots


def candidates(paths):
    """Checkpoint folders as given; a run folder becomes the newest checkpoint of each learner in it."""
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, META)):
            out.append(p)
            continue
        ck = os.path.join(p, "ckpt")
        newest = {}
        for d in os.listdir(ck):
            who, moves = d.rsplit("-", 1)
            if os.path.exists(os.path.join(ck, d, META)) and int(moves) > newest.get(who, (-1, ""))[0]:
                newest[who] = (int(moves), d)
        out += [os.path.join(ck, d) for _, d in sorted(newest.values(), key=lambda x: x[1])]
    return out


def behaviour(results, me):
    """Stats for policy name `me` from GameResults with events; opponents are grouped by policy name."""
    places, kinds_seen = [], Counter()
    aim_hit, aim_exp = Counter(), Counter()
    g_hit, g_n, r_hit, r_n = Counter(), Counter(), Counter(), Counter()
    lead = [0.0, 0.0]
    weak = [0.0, 0.0]
    for res in results:
        who = res.seats
        seat = next(s for s, n in who.items() if n == me)
        places.append(res.places[seat])
        kinds_seen.update(n for s, n in who.items() if s != seat)
        shot_me, since, window, prev = Counter(), set(), set(), None
        for e in res.events:
            if e["type"] != "action":
                continue
            a = e["actor"]
            if a != prev and a == seat:
                window, since = since, set()
            prev = a
            if e["kind"] != "shoot" or e["target"] == a:
                continue
            if a == seat:
                opps = [s for s in e["hp"] if s != seat]
                t = e["target"]
                for s in opps:
                    aim_exp[who[s]] += 1 / len(opps)
                aim_hit[who[t]] += 1
                if len(window) == 1:
                    (s,) = window
                    if s in opps:
                        r_n[who[s]] += 1
                        r_hit[who[s]] += (t == s) * len(opps)
                top = max(shot_me[s] for s in opps)
                tops = [s for s in opps if shot_me[s] == top]
                if top > 0 and len(tops) == 1:
                    g_n[who[tops[0]]] += 1
                    g_hit[who[tops[0]]] += (t == tops[0]) * len(opps)
                hps = {s: e["hp"][s] for s in opps}
                if len(set(hps.values())) > 1:
                    lead[0] += t in e["leaders"]
                    lead[1] += sum(s in e["leaders"] for s in opps) / len(opps)
                    lo = min(hps.values())
                    weak[0] += hps[t] == lo
                    weak[1] += sum(h == lo for h in hps.values()) / len(opps)
                window = set()
            elif e["target"] == seat:
                shot_me[a] += 1
                since.add(a)
    kinds = sorted(kinds_seen)
    return {
        "games": len(places), "mean_place": float(np.mean(places)),
        "se_place": float(np.std(places) / np.sqrt(len(places))),
        "win_rate": float(np.mean([p == 1 for p in places])),
        "leader_targeting": lead[0] / lead[1] if lead[1] else None,
        "weakest_targeting": weak[0] / weak[1] if weak[1] else None,
        "aim": {k: aim_hit[k] / aim_exp[k] for k in kinds if aim_exp[k]},
        "grudge": {k: [g_hit[k] / g_n[k], g_n[k]] for k in kinds if g_n[k]},
        "retaliation": {k: [r_hit[k] / r_n[k], r_n[k]] for k in kinds if r_n[k]},
    }


def evaluate(path, bots, n_games, seed=0):
    obs_dim, n_actions = env_dims(B.BuckshotMPEnv())
    pol = load_checkpoint(path, obs_dim, n_actions)
    pol.learning = True  # tagged as a learner, as at the co-training table; nothing is trained
    rng = np.random.default_rng(seed)

    def seat(seats):
        mine = seats[int(rng.integers(len(seats)))]
        return {s: pol if s == mine else bots[int(rng.integers(len(bots)))] for s in seats}

    r = Runner([pol], n_games=64, explore=False, seed=seed, log_events=True, seater=seat)
    results = []
    while len(results) < n_games:
        r.step()
        results += r.pop_results()
    return {"path": path, "algo": pol.algo, "name": pol.name, **behaviour(results[:n_games], pol.name)}


def print_table(rows, bots):
    names = [b.name for b in bots]
    print(f"\n{'candidate':<44}{'place':>7}{'win':>6}{'leader':>8}{'weakest':>8}")
    for r in rows:
        f = lambda v: f"{v:8.2f}" if v is not None else f"{'-':>8}"
        print(f"{r['label'] + ' ' + r['name'] + '@' + r['path'].rsplit('-', 1)[-1]:<44}"
              f"{r['mean_place']:7.3f}{r['win_rate']:6.2f}{f(r['leader_targeting'])}{f(r['weakest_targeting'])}")
    for metric in ("aim", "grudge", "retaliation"):
        print(f"\n{metric + ' (1 = chance)':<44}" + "".join(f"{n:>15}" for n in names))
        for r in rows:
            cells = []
            for n in names:
                v = r[metric].get(n)
                cells.append(f"{(v[0] if isinstance(v, list) else v):15.2f}" if v is not None else f"{'-':>15}")
            print(f"{r['label'] + ' ' + r['name']:<44}" + "".join(cells))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="checkpoint folders, or run folders (newest checkpoint per learner)")
    ap.add_argument("--label", default="", help='e.g. "before" or "after"')
    ap.add_argument("--bots", nargs="*", default=DEFAULT_BOTS, help=f"training bots, or held-out: {HELD_OUT}")
    ap.add_argument("--hide-tags", choices=["none", "name", "all"], default="none")
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/bot_eval.jsonl")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    bots = make_bots(args.bots, args.hide_tags)
    rows = []
    for path in candidates(args.paths):
        row = {"label": args.label, "bots": args.bots, "hide_tags": args.hide_tags,
               **evaluate(path, bots, args.games, args.seed)}
        rows.append(row)
        print(f"{args.label} {row['name']} ({path}): place {row['mean_place']:.3f} ± {row['se_place']:.3f}",
              flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    print_table(rows, bots)


if __name__ == "__main__":
    main()
