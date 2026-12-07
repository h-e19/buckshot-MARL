"""Collect every evaluation of the Sprint 2-3 work into results/evaluation.jsonl, in the order run.

    python results/collect.py

Sources: results/raw/ (outputs saved from each experiment), results/bot_eval.jsonl,
results/grand_tournament.jsonl, runs/lap1-cotrain-balanced-s1/log.jsonl, and numbers reported
in pull requests (marked source="PR #n"). One JSON object per line; every line has
"experiment" (number + name), "source" and the measured values. See docs/cotrain_results.html.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ROOT = os.path.dirname(HERE)
out = []


def add(exp, source, **row):
    out.append({"experiment": exp, "source": source, **row})


def tourney(path, exp):
    """Rows of a marl.evaluate tournament table."""
    lines = open(path, encoding="utf-8").read().splitlines()
    games = int(lines[0].split()[0])
    for ln in lines[2:]:
        m = re.match(r"\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)$", ln)
        if not m:
            break
        add(exp, os.path.relpath(path, ROOT), player=m[1], ordinal=float(m[2]), mu=float(m[3]),
            sigma=float(m[4]), seats=int(m[5]), win_rate=float(m[6]), mean_place=float(m[7]), games_total=games)


# 01 PPO warm start: base 30M (109 inputs, zero-padded) vs the same runs continued 10M on 148 inputs
tourney(os.path.join(RAW, "tourney_v3.txt"), "01 PPO warm start tournament")

# 02 DQN tuning screen (Person A, PR #13): win rate vs 3 random players, settled over 3.75-5M
for run, settled in [("buffer 1M", .838), ("default", .835), ("target every 500", .835), ("buffer 50k", .833),
                     ("eps over 0.25M", .831), ("eps over 3M", .830), ("lr 3e-4", .820), ("lr 3e-5", .809),
                     ("target every 8000", .803)]:
    add("02 DQN tuning screen", "PR #13", run=run, settled_win_rate_vs_random=settled, moves=5_000_000)
tourney(os.path.join(RAW, "tourney_dqn_ppo.txt"), "03 DQN vs PPO tournament")

# 04 from-scratch PPO on 148 inputs: self-play behaviour on every checkpoint (grudge watcher)
for ln in open(os.path.join(RAW, "ppo148_grudge_watch.txt"), encoding="utf-8"):
    m = re.match(r"\s*([\d,]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", ln)
    if m:
        add("04 from-scratch PPO self-play grudge", "results/raw/ppo148_grudge_watch.txt",
            moves=int(m[1].replace(",", "")), retaliation=float(m[2]), grudge=float(m[3]),
            leader_targeting=float(m[4]), weakest_targeting=float(m[5]), games=1000)
for ln in open(os.path.join(RAW, "ppo148_log.jsonl"), encoding="utf-8"):
    r = json.loads(ln)
    if "eval/win_rate_vs_random" in r:
        add("04 from-scratch PPO self-play grudge", "results/raw/ppo148_log.jsonl", moves=r["moves"],
            win_rate_vs_random=r["eval/win_rate_vs_random"], mean_place_vs_random=r["eval/mean_place_vs_random"])

# 05 heuristic_plus: gauntlet tuning rounds (one seat vs 3 trained agents), validation, tournament
for i in range(1, 7):
    for ln in open(os.path.join(RAW, f"round{i}.jsonl"), encoding="utf-8"):
        r = json.loads(ln)
        add("05 heuristic_plus gauntlet tuning", f"results/raw/round{i}.jsonl", round=i, **r)
for ln in open(os.path.join(RAW, "validate.jsonl"), encoding="utf-8"):
    add("05 heuristic_plus gauntlet tuning", "results/raw/validate.jsonl", round="validate (seed 1)",
        **json.loads(ln))
tourney(os.path.join(RAW, "tourney_hplus.txt"), "06 heuristic_plus tournament")

# 07 NFSP tuning screen (Person C, PR #15)
for run, settled in [("eta 0.3", .815), ("default", .812), ("avg lr 3e-4", .807), ("eta 0.2", .803),
                     ("avg batch 512", .803), ("reservoir 50k", .794), ("reservoir 300k", .793),
                     ("avg lr 3e-5", .787), ("avg batch 128", .786), ("eta 0.05", .778)]:
    add("07 NFSP tuning screen", "PR #15", run=run, settled_win_rate_vs_random=settled, moves=5_000_000)

# 08 per-opponent grudge: from-scratch PPO checkpoints in one seat vs mixed opponents (old tit_for_tat)
for r in json.load(open(os.path.join(RAW, "grudge_by_opp.json"), encoding="utf-8")):
    add("08 per-opponent grudge", "results/raw/grudge_by_opp.json", note="tit_for_tat = the first version",
        **r)

# 09 PPO learning curve: from-scratch checkpoints in one seat vs PPO v3-s1/s2 and DQN 5M
for ln in open(os.path.join(RAW, "ppo_curve.jsonl"), encoding="utf-8"):
    r = json.loads(ln)
    add("09 PPO learning curve vs strong field", "results/raw/ppo_curve.jsonl", **r)

# 10 8M checkpoints (PR #16, #17) and round robins of starting agents and bots (8,000 games each)
for run, s, p in [("dqn default s1", .851, 1.28), ("dqn buffer-1m s1", .850, 1.29)]:
    add("10 8M checkpoints", "PR #16", run=run, settled_win_rate_vs_random=s, mean_place_vs_random=p,
        moves=8_000_000)
for run, s, p in [("nfsp s1", .834, 1.31), ("nfsp s2", .828, 1.33)]:
    add("10 8M checkpoints", "PR #17", run=run, settled_win_rate_vs_random=s, mean_place_vs_random=p,
        moves=8_000_000)
for name, place, win in [("heuristic_plus", 2.153, .319), ("dqn 8M", 2.360, .350), ("tit_for_tat (rebuilt)", 2.477, .270),
                         ("bully", 2.524, .227), ("ppo scratch 8M", 2.532, .247), ("kingslayer", 2.535, .274),
                         ("heuristic", 2.690, .129), ("nfsp 8M", 2.721, .186)]:
    add("10 round robin: starting agents and bots", "printed output (strength round robin)", player=name,
        mean_place=place, win_rate=win, games=8000)
for name, place, win in [("heuristic_plus", 2.259, .293), ("survivor (chosen: self_below 0.4)", 2.404, .251),
                         ("dqn 8M", 2.471, .311), ("tit_for_tat", 2.500, .256), ("bully", 2.507, .237),
                         ("ppo scratch 8M", 2.519, .261), ("kingslayer", 2.553, .276), ("nfsp 8M", 2.709, .197)]:
    add("10 round robin: survivor variants", "printed output (survivor round robin)", player=name,
        mean_place=place, win_rate=win, games=12000)

# 11-14 bot evaluations: before, mid (2M), after (5M), tags hidden, held-out bots
STAGE = {"before": "11 before co-training vs bots", "mid": "13 mid co-training (2M) vs bots",
         "after": "14 after co-training vs bots", "before-hidden": "14 after co-training vs bots",
         "after-hidden": "14 after co-training vs bots", "before-heldout": "14 after co-training vs bots",
         "mid-heldout": "13 mid co-training (2M) vs bots", "after-heldout": "14 after co-training vs bots"}
for ln in open(os.path.join(HERE, "bot_eval.jsonl"), encoding="utf-8"):
    r = json.loads(ln)
    add(STAGE[r["label"]], "results/bot_eval.jsonl", **r)

# 12 the co-training run's own evaluations (every 1M moves per learner)
# (the run log lives with the checkpoints on branch a/s3-cotrain; skipped where it is absent)
log = os.path.join(ROOT, "runs/lap1-cotrain-balanced-s1/log.jsonl")
for ln in open(log, encoding="utf-8") if os.path.exists(log) else []:
    r = json.loads(ln)
    if "ppo/mixed/place" in r:
        add("12 co-training run", "runs/lap1-cotrain-balanced-s1/log.jsonl",
            **{k: v for k, v in r.items() if "/train/" not in k})

# 15 grand tournament
path = os.path.join(HERE, "grand_tournament.jsonl")
if os.path.exists(path):
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        r.pop("experiment", None)
        add("15 grand tournament", "results/grand_tournament.jsonl", **r)

with open(os.path.join(HERE, "evaluation.jsonl"), "w", encoding="utf-8") as f:
    for row in out:
        f.write(json.dumps(row) + "\n")
print(f"{len(out)} rows -> results/evaluation.jsonl")
