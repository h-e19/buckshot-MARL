"""Training entry point (lane B).

    python -m marl.train configs/selfplay_ppo.toml [--set run.total_moves=200000 ...]

Self-play against a league: the learning policy, frozen snapshots of it and
bots share the seats as set by the [league] table (marl/league.py); without
one, the learning policy owns every seat. Logs to stdout and
<store>/<run>/log.jsonl, and to W&B when run.wandb = true. Checkpoints go to
<store>/<run>/ckpt/ in the shared format (marl/checkpoint.py).

New algos plug in through make_agent() (ppo, dqn, nfsp, rainbow so far).
"""
import argparse
import json
import os
import time
import tomllib
from datetime import date

import numpy as np
import torch

import buckshot_env as B
from marl.checkpoint import save_checkpoint
from marl.league import League
from marl.policies.bots import RandomPolicy
from marl.runner import Runner
from marl.types import env_dims


def make_agent(algo, name, obs_dim, n_actions, cfg, seed=0):
    """Returns (policy, learner) for an algorithm name. `seed` seeds the algo's own coin flips."""
    if algo == "ppo":
        from marl.learners.ppo import PPOLearner, PPOPolicy
        pol = PPOPolicy(name, obs_dim, n_actions, hidden=cfg.get("hidden", [256, 256]))
        return pol, PPOLearner(pol, **cfg)
    if algo == "dqn":
        from marl.learners.dqn import DQNLearner, DQNPolicy
        pol = DQNPolicy(name, obs_dim, n_actions, hidden=cfg.get("hidden", [256, 256]),
                        frozen_epsilon=cfg.get("eps_end", 0.05), seed=seed)
        return pol, DQNLearner(pol, **{**cfg, "seed": seed})
    if algo == "nfsp":
        from marl.learners.nfsp import NFSPLearner, NFSPPolicy
        pol = NFSPPolicy(name, obs_dim, n_actions, hidden=cfg.get("hidden", [256, 256]),
                         frozen_epsilon=cfg.get("eps_end", 0.05), seed=seed,
                         eta=cfg.get("eta", 0.1), eval_mode=cfg.get("eval_mode", "sample"))
        return pol, NFSPLearner(pol, **{**cfg, "seed": seed})
    if algo == "rainbow":
        from marl.learners.rainbow import DEFAULTS, RainbowLearner, RainbowPolicy
        arch = {k: cfg.get(k, DEFAULTS[k]) for k in ("hidden", "atoms", "v_min", "v_max", "noise_std")}
        pol = RainbowPolicy(name, obs_dim, n_actions, **arch, seed=seed)
        return pol, RainbowLearner(pol, **{**cfg, "seed": seed})
    raise ValueError(f"unknown algo {algo!r}")


def evaluate_vs_random(policy, n_games, n_players, seed):
    """Win rate and mean place of `policy` in one seat against random players (seats shuffled)."""
    bots = [RandomPolicy(name=f"random{i}", seed=seed + i) for i in range(n_players - 1)]
    was = policy.learning
    policy.learning = False  # don't emit transitions during evaluation
    try:
        r = Runner([policy] + bots, n_games=min(64, n_games), n_players=n_players, seed=seed)
        results = []
        while len(results) < n_games:
            r.step()
            results += r.pop_results()
    finally:
        policy.learning = was
    places = [next(res.places[s] for s, nm in res.seats.items() if nm == policy.name)
              for res in results[:n_games]]
    return {"eval/win_rate_vs_random": float(np.mean([p == 1 for p in places])),
            "eval/mean_place_vs_random": float(np.mean(places))}


def parse_value(v):
    """--set values: JSON (numbers, lists, quoted strings), numbers with _ separators, else plain text."""
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        pass
    for kind in (int, float):
        try:
            return kind(v)  # accepts 60_000_000 like the TOML files do
        except ValueError:
            pass
    return v


def load_config(path, overrides):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for item in overrides:
        key, val = item.split("=", 1)
        section, name = key.split(".", 1)
        cfg.setdefault(section, {})[name] = parse_value(val)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. run.total_moves=100000")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    run, envc = cfg["run"], cfg["env"]
    algo = run["algo"]
    algo_cfg = cfg.get(algo, {})

    torch.set_num_threads(run.get("threads", 1))
    torch.manual_seed(run["seed"])
    name = run.get("name") or f"{run['laptop']}-{algo}-{date.today().isoformat()}-s{run['seed']}"
    out_dir = os.path.join(run["store"], name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    obs_dim, n_actions = env_dims(B.BuckshotMPEnv(n_players=envc["n_players"]))
    policy, learner = make_agent(algo, f"{algo}-self", obs_dim, n_actions, algo_cfg, seed=run["seed"])
    if run.get("init_from"):  # continue from a checkpoint, e.g. one upgraded by marl.warmstart
        from marl.checkpoint import load_checkpoint
        src = load_checkpoint(run["init_from"], obs_dim, n_actions)
        policy.net.load_state_dict(src.net.state_dict())  # same algo and hidden sizes required
        print(f"initialised from {run['init_from']}", flush=True)
    league_cfg = cfg.get("league", {})
    league = League.from_config(league_cfg, [policy], seed=run["seed"])
    runner = Runner([policy], n_games=envc["n_games"], n_players=envc["n_players"],
                    seed=run["seed"], max_steps=envc["max_steps"], seater=league.seat)

    wb = None
    if run.get("wandb"):
        import wandb
        wb = wandb.init(project=run["wandb_project"], name=name, config=cfg)

    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")

    def log(row):
        row = {"moves": moves, "time_s": round(time.time() - t0, 1), **row}
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()
        if wb:
            wb.log(row, step=moves)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)

    def checkpoint():
        nonlocal last_ckpt
        if moves == last_ckpt:
            return
        last_ckpt = moves
        path = save_checkpoint(policy, os.path.join(out_dir, "ckpt"), "", moves, obs_dim, n_actions,
                               config={algo: algo_cfg, "env": envc})
        print(f"checkpoint: {path}", flush=True)

    moves, games, truncated, last_ckpt = 0, 0, 0, -1
    next_eval, next_ckpt = 0, run["checkpoint_every"]
    snapshot_every = league_cfg.get("snapshot_every", 0)
    next_snap = snapshot_every
    t0 = time.time()
    while moves < run["total_moves"]:
        if moves >= next_eval:
            log(evaluate_vs_random(policy, run["eval_games"], envc["n_players"], seed=10_000 + moves))
            next_eval += run["eval_every"]
        ts = runner.step().get(policy.name, [])
        moves += len(ts)
        learner.add(ts)
        res = runner.pop_results()
        games += len(res)
        truncated += sum(r.truncated for r in res)
        if learner.ready():
            stats = learner.update()
            stats["games"] = games
            stats["truncated_games"] = truncated
            stats["moves_per_s"] = moves / max(time.time() - t0, 1e-9)
            stats.update(league.stats())
            log({f"train/{k}" if "/" not in k else k: v for k, v in stats.items()})
        if snapshot_every and moves >= next_snap:
            league.snapshot(moves)
            next_snap += snapshot_every
        if moves >= next_ckpt:
            checkpoint()
            next_ckpt += run["checkpoint_every"]

    log(evaluate_vs_random(policy, run["eval_games"], envc["n_players"], seed=99_999))
    checkpoint()
    log_f.close()
    open(os.path.join(out_dir, "DONE"), "w").close()  # lets the sweep skip finished runs
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
