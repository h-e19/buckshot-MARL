"""Behaviour analysis on top of BuckshotMPEnv's event log.

Each game's log is `env.events` (use `env.unwrapped.events` through PettingZoo
wrappers). Event types:

  reload  new load: live, blank, items_each
  start   n_players, first (who acts first), hp (starting HP)
  action  one step: actor, desc, kind (shoot/item/jam/steal/steal_jam), item,
          target, victim, the table before acting (hp, leaders, items_held,
          live_left, blank_left, inverted, sawed, known_chamber, p_live), and
          what happened (shell, damage, killed, healed, revealed, keep_turn)
  skip    a jammed seat lost its turn
  end     places (1 = winner), rewards, truncated

`labels` maps seats to agent names, one dict per game, so heterogeneous agents
can be compared however they were seated. Without labels the seat names are used.
"""
import random
from collections import Counter, defaultdict

import numpy as np

from buckshot_env import BuckshotMPEnv

P_LIVE_BINS = ["sure blank", "<=1/3", "1/3-1/2", "1/2-2/3", ">2/3", "sure live"]


def _bin(p):
    """Bucket the chance the chamber is live. 'sure' = glass, or the counts leave no doubt."""
    if p == 0.0:
        return "sure blank"
    if p == 1.0:
        return "sure live"
    if p <= 1 / 3:
        return "<=1/3"
    if p <= 1 / 2:
        return "1/3-1/2"
    if p <= 2 / 3:
        return "1/2-2/3"
    return ">2/3"


def run_games(policies, n_games, n_players=4, seed=0, max_steps=500, tags=None):
    """Play games with `policies` ({label: fn(obs, mask, rng) -> action}) seated at random.

    Labels are drawn with replacement when there are fewer policies than players,
    so one policy can fill several seats. Returns (games, labels).
    tags: optional {label: (tag name, frozen)} so trained agents see who sits where
    (see TAG_NAMES in buckshot_env); without it every seat is untagged.
    """
    rng = random.Random(seed)
    names = list(policies)
    games, labels = [], []
    for g in range(n_games):
        env = BuckshotMPEnv(n_players=n_players, max_steps=max_steps)
        seats = env.possible_agents
        seat_label = ({s: n for s, n in zip(seats, rng.sample(names, n_players))}
                      if len(names) >= n_players else
                      {s: rng.choice(names) for s in seats})
        opts = None
        if tags:
            opts = {"tags": {s: tags[seat_label[s]][0] for s in seats if seat_label[s] in tags},
                    "frozen": {s: tags[seat_label[s]][1] for s in seats if seat_label[s] in tags}}
        env.reset(seed=seed * 1_000_003 + g, options=opts)
        nprng = np.random.default_rng(seed * 1_000_003 + g)
        for agent in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            if term or trunc:
                env.step(None)
                continue
            env.step(int(policies[seat_label[agent]](obs["observation"], obs["action_mask"], nprng)))
        games.append(env.events)
        labels.append(seat_label)
    return games, labels


def random_policy(obs, mask, rng):
    return rng.choice(np.flatnonzero(mask))


def summarize(games, labels=None):
    if labels is None:
        labels = [None] * len(games)
    lab = lambda m, s: (m or {}).get(s, s)

    out = {"games": len(games)}
    lengths, truncated = [], 0
    place_sum, place_n, wins = defaultdict(float), Counter(), Counter()
    first_wins = 0
    self_shots = defaultdict(lambda: [0, 0])          # p_live bin -> [self, total shots]
    leader_hit, leader_exp, other_shots, hp_choice_shots = 0.0, 0.0, 0, 0
    weakest_hit, weakest_exp = 0.0, 0.0
    revenge_hit, revenge_exp, revenge_n = 0.0, 0.0, 0
    grudge_hit, grudge_exp, grudge_n = 0.0, 0.0, 0
    aggression = defaultdict(Counter)                 # actor label -> Counter(target label)
    item_use = defaultdict(Counter)                   # actor label -> Counter(item)
    actions_by = Counter()

    for events, m in zip(games, labels):
        start = next(e for e in events if e["type"] == "start")
        end = next((e for e in events if e["type"] == "end"), None)
        acts = [e for e in events if e["type"] == "action"]
        lengths.append(len(acts))
        if end:
            truncated += end["truncated"]
            for s, p in end["places"].items():
                place_sum[lab(m, s)] += p
                place_n[lab(m, s)] += 1
                wins[lab(m, s)] += p == 1
            first_wins += end["places"].get(start["first"]) == 1

        shot_at_since = defaultdict(set)   # seat -> who shot at it since its last turn
        shot_at_total = defaultdict(Counter)  # seat -> shots aimed at it this game, by shooter
        window, prev = set(), None         # shooters to answer this turn, if any
        for e in acts:
            a = e["actor"]
            if a != prev:                  # a new turn starts
                window, shot_at_since[a] = shot_at_since[a], set()
            prev = a
            if e["kind"] == "shoot" and e["target"] != a:
                opps = [s for s in e["hp"] if s != a]
                if window:                 # first shot at an opponent after being shot at
                    back = [s for s in opps if s in window]
                    if back:
                        revenge_n += 1
                        revenge_hit += e["target"] in back
                        revenge_exp += len(back) / len(opps)
                    window = set()
                c = shot_at_total[a]
                if len({c[s] for s in opps}) > 1:  # someone has shot at a more than the rest
                    top = max(c[s] for s in opps)
                    grudge_n += 1
                    grudge_hit += c[e["target"]] == top
                    grudge_exp += sum(c[s] == top for s in opps) / len(opps)
                shot_at_since[e["target"]].add(a)
                shot_at_total[e["target"]][a] += 1

        for e in acts:
            who = lab(m, e["actor"])
            actions_by[who] += 1
            if e["item"]:
                item_use[who][e["item"] if e["kind"] != "steal" else "steal:" + e["item"]] += 1
            if e["kind"] == "shoot":
                b = self_shots[_bin(e["p_live"])]
                b[0] += e["target"] == e["actor"]
                b[1] += 1
                if e["target"] != e["actor"]:
                    opps = [s for s in e["hp"] if s != e["actor"]]
                    lo = min(e["hp"][s] for s in opps)
                    other_shots += 1
                    # all opponents on the same HP: HP can't guide the choice, and the shot would
                    # count as a perfect match for both ratios, pulling them towards 1
                    if len({e["hp"][s] for s in opps}) > 1:
                        hp_choice_shots += 1
                        leader_hit += e["target"] in e["leaders"]
                        leader_exp += sum(s in e["leaders"] for s in opps) / len(opps)
                        weakest_hit += e["hp"][e["target"]] == lo
                        weakest_exp += sum(e["hp"][s] == lo for s in opps) / len(opps)
            for key in ("target", "victim"):
                t = e.get(key)
                if t and t != e["actor"]:
                    aggression[who][lab(m, t)] += 1

    out["mean_actions_per_game"] = float(np.mean(lengths)) if lengths else 0.0
    out["truncated_games"] = truncated
    out["first_mover_win_rate"] = first_wins / max(len(games), 1)
    out["agents"] = {
        k: {"games": place_n[k], "win_rate": wins[k] / place_n[k], "mean_place": place_sum[k] / place_n[k]}
        for k in sorted(place_n)
    }
    out["self_shot_rate_by_p_live"] = {
        name: (self_shots[name][0] / self_shots[name][1], self_shots[name][1])
        for name in P_LIVE_BINS if self_shots[name][1]
    }
    # >1 means the HP leader (or the weakest opponent) is shot more than picking a target at random
    # would. Counted only over shots where the opponents' HP differed (hp_choice_shots).
    out["leader_targeting_ratio"] = leader_hit / leader_exp if leader_exp else None
    out["weakest_targeting_ratio"] = weakest_hit / weakest_exp if weakest_exp else None
    out["shots_at_others"] = other_shots
    out["hp_choice_shots"] = hp_choice_shots
    # >1 means a seat shot at since its last turn shoots back at a shooter more than chance
    out["retaliation_ratio"] = revenge_hit / revenge_exp if revenge_exp else None
    out["retaliation_shots"] = revenge_n
    # >1 means seats shoot whoever has shot at them most this game more than chance
    out["grudge_ratio"] = grudge_hit / grudge_exp if grudge_exp else None
    out["grudge_shots"] = grudge_n
    out["aggression"] = {k: dict(v) for k, v in sorted(aggression.items())}
    out["item_use_per_100_actions"] = {
        k: {i: round(100 * c / actions_by[k], 2) for i, c in v.most_common()} for k, v in sorted(item_use.items())
    }
    return out


def print_report(s):
    print(f"games {s['games']}  mean actions {s['mean_actions_per_game']:.1f}  "
          f"truncated {s['truncated_games']}  first-mover win rate {s['first_mover_win_rate']:.3f}")
    print("agents:")
    for k, v in s["agents"].items():
        print(f"  {k:>10}  games {v['games']:>6}  win {v['win_rate']:.3f}  mean place {v['mean_place']:.2f}")
    print("shoot self, by chance the chamber is live (actor's view):")
    for name, (rate, n) in s["self_shot_rate_by_p_live"].items():
        print(f"  {name:>12}: {rate:.3f}  (n={n})")
    lt, wt = s["leader_targeting_ratio"], s["weakest_targeting_ratio"]
    n, m = s["shots_at_others"], s["hp_choice_shots"]
    fmt = lambda r: "n/a" if r is None else f"{r:.2f}"  # noqa: E731
    print(f"targeting vs random (1.0 = no preference): leader {fmt(lt)}  weakest {fmt(wt)}  "
          f"over {m} shots where opponents' HP differed ({n - m} of {n} shots at others left out: all equal HP)")
    rr, gr = s["retaliation_ratio"], s["grudge_ratio"]
    print(f"shooting back (1.0 = chance): retaliation {rr:.2f} over {s['retaliation_shots']} shots  "
          f"grudge {gr:.2f} over {s['grudge_shots']} shots")
    print("aggression (shots, jams, steals) actor -> target:")
    for k, v in s["aggression"].items():
        print(f"  {k:>10} -> " + ", ".join(f"{t}: {c}" for t, c in sorted(v.items())))
    print("item use per 100 actions:")
    for k, v in s["item_use_per_100_actions"].items():
        print(f"  {k:>10}: " + ", ".join(f"{i} {r}" for i, r in v.items()))


if __name__ == "__main__":
    def shoot_others(obs, mask, rng):
        """Toy policy for a demo: never shoots itself if it can shoot someone else."""
        legal = np.flatnonzero(mask)
        others = [a for a in legal if 1 <= a < 4]
        return rng.choice(others) if others else rng.choice(legal)

    games, labels = run_games({"random": random_policy, "aggressive": shoot_others}, 2000, n_players=4)
    print_report(summarize(games, labels))
