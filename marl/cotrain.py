"""Co-training (Sprint 3): several separate learners at one table.

    python -m marl.cotrain configs/cotrain_balanced.toml --set run.seed=1 run.name="cotrain-balanced-s1"

Each [[learner]] (e.g. PPO, DQN and NFSP) is its own network with its own learner and
optimiser; they share the games. Seats are filled by the league (marl/league.py):
`latest` goes to the learners, `past` to frozen snapshots of any of them, `bot` to the
bots. The tables are mixed, so every seat is tagged with who sits there (the policy's
algo, or the bot's tag) and whether it is frozen.

Equal move budgets: every learner trains on `run.moves_per_learner` of its own moves.
A learner that falls behind (it dies earlier, so plays fewer moves per game) is seated
more often; one that reaches its budget stops being seated and stops learning, and the
run ends when all have. Everything on the schedule (eval, snapshots, checkpoints) runs
on the mean of the learners' move counts.

Each eval writes, per learner:
  <name>/eval/win_rate_vs_random, mean_place_vs_random   one seat vs 3 random players
  <name>/mixed/place                                     mean place at a learners-and-bots table
  <name>/mixed/aim/<other>                               shots at <other>'s seats / chance (1 = no preference)
  <name>/mixed/grudge, retaliation                       as in behavior.py, 1 = chance
The aim matrix over training is the "who targets whom by algorithm" signal.
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict
from datetime import date

import numpy as np
import torch

import buckshot_env as B
from marl.checkpoint import load_checkpoint, save_checkpoint
from marl.league import League
from marl.runner import Runner
from marl.train import evaluate_vs_random, load_config, make_agent
from marl.types import env_dims

LEARNER_KEYS = {"name", "algo", "init_from"}  # other keys in a [[learner]] table override its algo's settings


def build_learner(spec, cfg, obs_dim, n_actions, seed):
    """(policy, learner, settings) for one [[learner]] table, optionally started from a checkpoint."""
    algo, name = spec["algo"], spec["name"]
    settings = {**cfg.get(algo, {}), **{k: v for k, v in spec.items() if k not in LEARNER_KEYS}}
    policy, learner = make_agent(algo, name, obs_dim, n_actions, settings, seed=seed)
    if spec.get("init_from"):
        src = load_checkpoint(spec["init_from"], obs_dim, n_actions)
        if src.algo != algo:
            raise ValueError(f"learner {name!r} is {algo} but {spec['init_from']} is {src.algo}")
        policy.net.load_state_dict(src.net.state_dict())  # same hidden sizes required
        if hasattr(policy, "avg_net"):  # NFSP: the average policy is what it plays at eval and frozen
            policy.avg_net.load_state_dict(src.avg_net.state_dict())
        if hasattr(learner, "target"):  # DQN: the target net must start from the loaded weights too
            learner.target.load_state_dict(policy.net.state_dict())
        elif hasattr(learner, "br"):     # NFSP wraps a DQN learner
            learner.br.target.load_state_dict(policy.net.state_dict())
    return policy, learner, settings


def balance_weights(moves, budget, chunk):
    """Seating weight per learner: 0 once at budget; otherwise 1, plus 1 for every `chunk`
    moves it trails the mean (minus for leading it, floored at 0.1)."""
    moves = np.asarray(moves, dtype=float)
    w = np.maximum(0.1, 1.0 + (moves.mean() - moves) / chunk)
    w[moves >= budget] = 0.0
    return w


def shot_stats(results, learner_names):
    """Mixed-table behaviour per learner from GameResults with events (see module docstring)."""
    place = defaultdict(list)
    aim_hit, aim_exp = defaultdict(Counter), defaultdict(Counter)
    grudge = defaultdict(lambda: [0.0, 0.0])
    revenge = defaultdict(lambda: [0.0, 0.0])
    for res in results:
        who = res.seats  # seat -> policy name
        for s, p in res.places.items():
            place[who[s]].append(p)
        shot_at_since, shot_at_total = defaultdict(set), defaultdict(Counter)
        window, prev = set(), None
        for e in res.events:
            if e["type"] != "action":
                continue
            a = e["actor"]
            if a != prev:
                window, shot_at_since[a] = shot_at_since[a], set()
            prev = a
            if e["kind"] != "shoot" or e["target"] == a:
                continue
            me = who[a]
            opps = [s for s in e["hp"] if s != a]
            if me in learner_names:
                for s in opps:
                    aim_exp[me][who[s]] += 1 / len(opps)
                aim_hit[me][who[e["target"]]] += 1
                if window:
                    back = [s for s in opps if s in window]
                    if back:
                        revenge[me][0] += e["target"] in back
                        revenge[me][1] += len(back) / len(opps)
                c = shot_at_total[a]
                if len({c[s] for s in opps}) > 1:
                    top = max(c[s] for s in opps)
                    grudge[me][0] += c[e["target"]] == top
                    grudge[me][1] += sum(c[s] == top for s in opps) / len(opps)
            window = set()
            shot_at_since[e["target"]].add(a)
            shot_at_total[e["target"]][a] += 1
    out = {}
    for n in learner_names:
        if place[n]:
            out[f"{n}/mixed/place"] = float(np.mean(place[n]))
        for other, exp in aim_exp[n].items():
            if exp >= 20:  # skip pairs with too few shots to mean anything
                out[f"{n}/mixed/aim/{other}"] = aim_hit[n][other] / exp
        for key, (hit, exp) in (("grudge", grudge[n]), ("retaliation", revenge[n])):
            if exp:
                out[f"{n}/mixed/{key}"] = hit / exp
    return out


def mixed_table_report(learners, bots, n_games, n_players, seed):
    """Learners (as they are now, learning tag on) and bots, seated at random, greedy play."""
    pool = list(learners) + list(bots)
    rng = np.random.default_rng(seed)

    def seat(seats):
        return {s: pool[rng.integers(len(pool))] for s in seats}

    r = Runner(pool, n_games=min(64, n_games), n_players=n_players, explore=False, seed=seed,
               log_events=True, seater=seat)
    results = []
    while len(results) < n_games:
        r.step()  # learners' transitions are dropped: nothing here is learned
        results += r.pop_results()
    return shot_stats(results[:n_games], [p.name for p in learners])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. run.moves_per_learner=8000000")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    run, envc, league_cfg = cfg["run"], cfg["env"], cfg.get("league", {})
    specs = cfg["learner"]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"learner names must be unique, got {names}")

    torch.set_num_threads(run.get("threads", 1))
    torch.manual_seed(run["seed"])
    name = run.get("name") or f"{run['laptop']}-cotrain-{date.today().isoformat()}-s{run['seed']}"
    out_dir = os.path.join(run["store"], name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    obs_dim, n_actions = env_dims(B.BuckshotMPEnv(n_players=envc["n_players"]))
    agents = []  # (policy, learner, settings)
    for i, spec in enumerate(specs):
        agents.append(build_learner(spec, cfg, obs_dim, n_actions, seed=run["seed"] * 100 + i))
        print(f"learner {spec['name']} ({spec['algo']})"
              + (f" from {spec['init_from']}" if spec.get("init_from") else " from scratch"), flush=True)
    policies = [a[0] for a in agents]
    league = League.from_config({"latest": 0.7, "past": 0.1, "bot": 0.2, **league_cfg}, policies, seed=run["seed"])
    runner = Runner(policies, n_games=envc["n_games"], n_players=envc["n_players"],
                    seed=run["seed"], max_steps=envc["max_steps"], seater=league.seat)

    wb = None
    if run.get("wandb"):
        import wandb
        wb = wandb.init(project=run["wandb_project"], name=name, config=cfg)
    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")
    budget, chunk = run["moves_per_learner"], league_cfg.get("balance_chunk", 200_000)
    moves = {n: 0 for n in names}
    t0 = time.time()

    def clock():
        return int(np.mean(list(moves.values())))

    def log(row, quiet=False):
        row = {"moves": clock(), "time_s": round(time.time() - t0, 1),
               **{f"{n}/moves": m for n, m in moves.items()}, **row}
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()
        if wb:
            wb.log(row, step=row["moves"])
        if not quiet:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                  flush=True)

    def evaluate(seed):
        row = {}
        for p in policies:
            r = evaluate_vs_random(p, run["eval_games"], envc["n_players"], seed=seed)
            row.update({f"{p.name}/{k}": v for k, v in r.items()})
        row.update(mixed_table_report(policies, league.bots, run.get("mixed_games", 400),
                                      envc["n_players"], seed=seed + 1))
        log(row)

    saved = set()

    def checkpoint():
        for p, _, settings in agents:
            if (p.name, moves[p.name]) in saved:
                continue
            saved.add((p.name, moves[p.name]))
            path = save_checkpoint(p, os.path.join(out_dir, "ckpt"), "", moves[p.name], obs_dim, n_actions,
                                   config={p.algo: settings, "env": envc, "cotrain": name})
            print(f"checkpoint: {path}", flush=True)

    next_eval, next_ckpt = 0, run["checkpoint_every"]
    snapshot_every = league_cfg.get("snapshot_every", 0)
    next_snap, games, truncated = snapshot_every, 0, 0
    while min(moves.values()) < budget:
        if clock() >= next_eval:
            evaluate(seed=10_000 + clock())
            next_eval += run["eval_every"]
        league.learner_weights = balance_weights([moves[n] for n in names], budget, chunk)
        out = runner.step()
        for p, learner, _ in agents:
            ts = out.get(p.name, [])
            room = budget - moves[p.name]
            if room <= 0 or not ts:
                continue  # at budget: games already under way still play it, but it learns no more
            ts = ts[:room]
            moves[p.name] += len(ts)
            learner.add(ts)
            if learner.ready():
                stats = learner.update()
                log({f"{p.name}/train/{k}": v for k, v in stats.items()}, quiet=True)
        res = runner.pop_results()
        games += len(res)
        truncated += sum(r.truncated for r in res)
        if snapshot_every and clock() >= next_snap:
            league.snapshot(clock())
            next_snap += snapshot_every
            log({"games": games, "truncated_games": truncated,
                 "moves_per_s": sum(moves.values()) / max(time.time() - t0, 1e-9),
                 **{f"league/weight/{n}": float(w) for n, w in zip(names, league.learner_weights)},
                 **league.stats()})
        if clock() >= next_ckpt:
            checkpoint()
            next_ckpt += run["checkpoint_every"]

    evaluate(seed=99_999)
    checkpoint()
    log_f.close()
    open(os.path.join(out_dir, "DONE"), "w").close()
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
