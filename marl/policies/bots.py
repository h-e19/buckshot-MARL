"""Non-learning policies, owned by lane A.

RandomPolicy is the reference implementation of the Policy contract and the
first baseline opponent. HeuristicPolicy plays by fixed rules and is the
baseline every learner has to beat. TitForTatPolicy is the heuristic that
shoots back, for testing whether learners respond to retaliation.
HeuristicPlusPolicy is a much stronger heuristic for the same tag slot, and
the base for bots with a personality.
"""
import json
import os

import numpy as np

from buckshot_env import (BASE_OBS, BEER, CIGS, GLASS, INVERT, MAX_SHELLS, MEM_SHOT_ME, MEMORY_PER_SEAT,
                          OBS_V2, PER_PLAYER_OBS, PHONE, RECENT_PER_SEAT, REMOTE, SAW, SEATS, SHOT_ME,
                          STEALABLE, UNTARGETED)
from marl.checkpoint import register

# action layout, as in BuckshotMPEnv.__init__
A_ITEM = SEATS
A_JAM = A_ITEM + len(UNTARGETED)
A_STEAL = A_JAM + SEATS - 1
A_STEAL_JAM = A_STEAL + (SEATS - 1) * len(STEALABLE)
# observation layout, as in BuckshotMPEnv.observe
PUB = SEATS * PER_PLAYER_OBS        # live left, blanks left, inverted, sawed, clockwise
KNOWN = PUB + 5                     # MAX_SHELLS slots: -1 unknown, 0 blank, 1 live
RECENT = BASE_OBS                   # per other seat, since my last turn: RECENT_PER_SEAT counts
MEMORY = OBS_V2                     # per other seat, this game: MEMORY_PER_SEAT counts


@register("random")
class RandomPolicy:
    """Picks uniformly among legal actions."""
    tag = None  # no tag slot: random seats show only their frozen bit (slot 4 went to survivor)
    learning = False

    def __init__(self, name: str = "random", seed: int | None = None):
        self.name = name
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask, explore=True):
        mask = np.asarray(mask)
        actions = np.empty(len(mask), dtype=np.int64)
        for i, row in enumerate(mask):
            legal = np.flatnonzero(row)
            actions[i] = self.rng.choice(legal)
        return actions, [{} for _ in range(len(mask))]

    def save(self, path):
        with open(os.path.join(path, "random.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, "seed": self.seed}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "random.json"), encoding="utf-8") as f:
            return cls(**json.load(f))


@register("heuristic")
class HeuristicPolicy:
    """Fixed rules, first match wins:

    1. below starting HP: smoke
    2. chamber unknown: glass, or steal one with adrenaline
    3. sure blank: invert it if possible, else shoot self (keeps the turn)
    4. sure live: saw (or steal one), then shoot the weakest opponent
    5. holding a jammer: jam the strongest opponent
    6. still unsure: phone, then shoot self if live < 1/2, else the weakest opponent
    """
    learning = False

    def __init__(self, name: str = "heuristic"):
        self.name = name

    def act(self, obs, mask, explore=True):
        obs, mask = np.asarray(obs), np.asarray(mask)
        actions = np.array([self._pick(o, m) for o, m in zip(obs, mask)], dtype=np.int64)
        return actions, [{} for _ in range(len(mask))]

    @staticmethod
    def p_live(o):
        """Chance the chamber is live, from the public counts and the shells this seat knows."""
        known = o[KNOWN:KNOWN + MAX_SHELLS]
        if known[0] >= 0:
            return float(known[0])
        later = known[1:][known[1:] >= 0]
        live = o[PUB] - later.sum()
        blank = o[PUB + 1] - (1 - later).sum()
        p = live / max(live + blank, 1)
        return 1.0 - p if o[PUB + 2] else p

    def _pick(self, o, m):
        def item(k):
            return A_ITEM + UNTARGETED.index(k)

        def steal(k):  # from the first opponent holding k
            for j in range(SEATS - 1):
                a = A_STEAL + j * len(STEALABLE) + STEALABLE.index(k)
                if m[a]:
                    return a
            return None

        hp = [o[i * PER_PLAYER_OBS] for i in range(SEATS)]
        opps = [off for off in range(1, SEATS) if m[off]]  # shootable = alive
        weakest = min(opps, key=lambda off: hp[off]) if opps else 0
        strongest = max(opps, key=lambda off: hp[off]) if opps else 0
        p = self.p_live(o)

        if m[item(CIGS)] and hp[0] < o[1]:
            return item(CIGS)
        if 0 < p < 1:
            if m[item(GLASS)]:
                return item(GLASS)
            if (a := steal(GLASS)) is not None:
                return a
        if p == 0:
            if m[item(INVERT)]:
                return item(INVERT)
            return 0
        if p == 1:
            if m[item(SAW)]:
                return item(SAW)
            if not o[PUB + 3] and (a := steal(SAW)) is not None:
                return a
            return weakest
        if m[A_JAM + strongest - 1]:
            return A_JAM + strongest - 1
        if m[item(PHONE)]:
            return item(PHONE)
        return 0 if p < 0.5 else weakest

    def save(self, path):
        with open(os.path.join(path, "heuristic.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "heuristic.json"), encoding="utf-8") as f:
            return cls(**json.load(f))


PLUS_DEFAULTS = dict(
    # Chosen by playing ~50 variants, 3,000 games each, in one seat against trained PPO and DQN
    # (marl/policies/bots.py history and docs/sprints.html have the numbers).
    self_below=0.2,         # shoot self when the chamber is live with less than this chance...
    self_below_hp1=0.2,     # ...or less than this at 1 HP, where a live shell kills
    beer_from=0.25,         # with beer and p_live in [beer_from, beer_to): rack the shell instead
    beer_to=0.6,
    saw_from=0.5,           # saw before shooting an opponent when p_live >= this
    invert_below=0.5,       # invert an unknown chamber when p_live < this, then shoot an opponent
    invert_blank=True,      # invert a known blank and shoot (False: shoot self on it, keeping the turn)
    phone_sure=False,       # on a sure live shell, use the phone first (it informs my next turn)
    jam="target",           # whom to jam: target (whoever I'm about to shoot, so they can't hit back
                            # next turn), strongest (most HP), next (who acts after me), threat, none
    jam_when="unsure",      # strongest/next/threat only: unsure = when the chamber is unknown,
                            # always = also before a sure shot
    defend_hp=0,            # at this HP or less, and the weakest at the table: jam whoever acts next
                            # before ending the turn (0 = off)
    remote="none",          # none, or away: flip direction when the next actor is the bigger threat
    target="score",         # opponent to shoot once kills are taken: score (the w_* weights below),
                            # weakest, threat, leader (most HP), attacker (tit_for_tat), hostile (whoever has shot at me most), weakest_hostile,
                            # mixed (sure shells: weakest; unsure ones: most hostile)
    w_hp=1.0,               # score: per HP the target is below the healthiest opponent
    w_late=0.6,             # score: for acting late (0 = acts right after me, 1 = acts last): a late
                            # target can't hit back before the others have had their turn
    w_host=0.5,             # score: per shot the target has aimed at me this game
    steal_cigs=True, steal_beer=False, steal_inverter=True, steal_jam=True,
)


@register("heuristic_plus")
class HeuristicPlusPolicy(HeuristicPolicy):
    """The heuristic bot, made stronger. Sits in the heuristic tag slot (tag = "heuristic").

    First match wins, every rule reading only the agent's own observation:
     1. a saw is on the gun: shoot the chosen opponent
     2. hurt: smoke, or steal cigs
     3. chamber unknown: glass, or steal glass
     4. sure blank: invert it (own or stolen) and shoot, else shoot self (keeps the turn)
     5. sure live: shoot an opponent (below)
     6. still unsure: phone (only when it can reveal something), invert a likely blank, rack a
        middling shell with beer (a risk-free shoot-self), shoot self on a very likely blank,
        otherwise shoot an opponent, sawing first from 50% live
    Shooting an opponent: take any kill on offer (sawing when that makes it one, never sawing
    for overkill); otherwise pick by score: low HP, acting late in the turn order (can't hit back
    soon), and having shot at me already (no new enemy). Then jam that target, so it can't hit back
    on its next turn, and shoot. Every rule is a setting in PLUS_DEFAULTS, so variants with a
    personality can be built from the same base.
    """
    tag = "heuristic"

    def __init__(self, name: str = "heuristic_plus", **params):
        super().__init__(name)
        unknown = set(params) - set(PLUS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        self.params = {**PLUS_DEFAULTS, **params}

    # --- reading the observation (offsets are seats clockwise from me; 0 = me)
    @staticmethod
    def _hp(o, off):
        return o[off * PER_PLAYER_OBS]

    @staticmethod
    def _inv(o, off, k):
        return o[off * PER_PLAYER_OBS + 4 + k]

    @classmethod
    def _threat(cls, o, off):
        items = o[off * PER_PLAYER_OBS + 4: (off + 1) * PER_PLAYER_OBS].sum()
        return cls._hp(o, off) + 0.5 * items + 2 * (cls._inv(o, off, SAW) > 0)

    @staticmethod
    def attacker(o, m):
        """Offset (1..3) of the living opponent to shoot back at, or None if nobody has shot at us."""
        opps = [off for off in range(1, SEATS) if m[off]]
        recent = {off: o[RECENT + (off - 1) * RECENT_PER_SEAT + SHOT_ME] for off in opps}
        game = {off: o[MEMORY + (off - 1) * MEMORY_PER_SEAT + MEM_SHOT_ME] for off in opps}
        for counts in (recent, game):
            if opps and max(counts.values()) > 0:
                return max(opps, key=lambda off: (counts[off], game[off]))
        return None

    @staticmethod
    def _hostility(o, off):
        """Shots this seat has aimed at me this game (game memory)."""
        return o[OBS_V2 + (off - 1) * MEMORY_PER_SEAT + MEM_SHOT_ME]

    @staticmethod
    def _order(o, clockwise):
        return [1, 2, 3] if clockwise else [3, 2, 1]

    @classmethod
    def _next_actor(cls, o, opps, clockwise):
        """Who plays after me in this direction: first living seat that is not jammed."""
        for off in cls._order(o, clockwise):
            if off in opps and not o[off * PER_PLAYER_OBS + 2]:
                return off
        return None

    def _pick(self, o, m):
        P = self.params
        item = lambda k: A_ITEM + UNTARGETED.index(k)  # noqa: E731

        def steal(k):
            ways = [A_STEAL + j * len(STEALABLE) + STEALABLE.index(k) for j in range(SEATS - 1)]
            ways = [a for a in ways if m[a]]
            return ways[0] if ways else None

        def has(k):
            return bool(m[item(k)])

        hp = [self._hp(o, off) for off in range(SEATS)]
        opps = [off for off in range(1, SEATS) if m[off]]
        if not opps:
            return 0
        p = self.p_live(o)
        sawed = bool(o[PUB + 3])
        n_shells = o[PUB] + o[PUB + 1]
        clockwise = bool(o[PUB + 4])
        can_saw = not sawed and (has(SAW) or steal(SAW) is not None)

        def target(dmg):
            """Kills first (the biggest threat among them), then by the target setting.
            target="attacker" (tit_for_tat) goes before kills: it always answers whoever shot it."""
            if P["target"] == "attacker" and (t := self.attacker(o, m)) is not None:
                return t
            kills = [off for off in opps if hp[off] <= dmg]
            if kills:
                return max(kills, key=lambda off: (hp[off], self._threat(o, off)))
            if P["target"] == "score":
                order = [off for off in self._order(o, clockwise) if off in opps]
                late = {off: i / max(len(order) - 1, 1) for i, off in enumerate(order)}
                top = max(hp[off] for off in opps)
                return max(opps, key=lambda off: (P["w_hp"] * (top - hp[off]) + P["w_late"] * late[off]
                                                  + P["w_host"] * self._hostility(o, off), -hp[off]))
            if P["target"] == "mixed":
                if p == 1:
                    return min(opps, key=lambda off: (hp[off], -self._hostility(o, off)))
                return max(opps, key=lambda off: (self._hostility(o, off), -hp[off]))
            if P["target"] == "threat":
                return max(opps, key=lambda off: (self._threat(o, off), -hp[off]))
            if P["target"] == "leader":
                return max(opps, key=lambda off: (hp[off], self._threat(o, off)))
            if P["target"] == "hostile":
                return max(opps, key=lambda off: (self._hostility(o, off), -hp[off]))
            if P["target"] == "weakest_hostile":
                return min(opps, key=lambda off: (hp[off], -self._hostility(o, off)))
            return min(opps, key=lambda off: (hp[off], -self._threat(o, off)))

        def shoot_opponent(allow_saw):
            dmg = 2 if (sawed or (allow_saw and can_saw)) else 1
            t = target(dmg)
            if allow_saw and not sawed and can_saw and hp[t] > 1:   # no overkill
                if has(SAW):
                    return item(SAW)
                return steal(SAW)
            sure_kill = p == 1 and hp[t] <= dmg
            if hp[0] <= P["defend_hp"] and hp[0] <= min(hp[off] for off in opps):
                nxt = self._next_actor(o, opps, clockwise)
                if nxt is not None and not (sure_kill and nxt == t) and (a := jam(only=nxt)) is not None:
                    return a
            if P["jam"] == "target" and not sure_kill and (a := jam(only=t)) is not None:
                return a
            if P["remote"] == "away" and has(REMOTE):
                here, there = (self._next_actor(o, opps, clockwise), self._next_actor(o, opps, not clockwise))
                if here is not None and there is not None and here != there \
                        and self._threat(o, here) > self._threat(o, there) + 1:
                    return item(REMOTE)
            return t

        def jam(only=None):
            if only is None and P["jam"] in ("none", "target"):
                return None
            if only is not None:
                order = [only]
            elif P["jam"] == "next":
                who = self._next_actor(o, opps, clockwise)
                order = [who] if who is not None else []
            elif P["jam"] == "threat":
                order = sorted(opps, key=lambda off: -self._threat(o, off))
            else:
                order = sorted(opps, key=lambda off: -hp[off])
            for off in order:
                if m[A_JAM + off - 1]:
                    return A_JAM + off - 1
                if P["steal_jam"]:
                    for j in range(SEATS - 1):
                        if m[A_STEAL_JAM + j * (SEATS - 1) + off - 1]:
                            return A_STEAL_JAM + j * (SEATS - 1) + off - 1
            return None

        # 1. a saw is on: commit to the shot
        if sawed:
            return shoot_opponent(False)
        # 2. heal
        if hp[0] < o[1]:
            if has(CIGS):
                return item(CIGS)
            if P["steal_cigs"] and (a := steal(CIGS)) is not None:
                return a
        # 3. look
        if 0 < p < 1:
            if has(GLASS):
                return item(GLASS)
            if (a := steal(GLASS)) is not None:
                return a
        # 4. sure blank
        if p == 0:
            if P["invert_blank"]:
                if has(INVERT):
                    return item(INVERT)
                if P["steal_inverter"] and (a := steal(INVERT)) is not None:
                    return a
            return 0
        # 5. sure live
        if p == 1:
            if P["jam_when"] == "always" and (a := jam()) is not None:
                return a
            if P["phone_sure"] and has(PHONE) and n_shells > 2:
                return item(PHONE)
            return shoot_opponent(True)
        # 6. unsure
        if (a := jam()) is not None:
            return a
        if has(PHONE) and n_shells > 2:
            return item(PHONE)
        if p < P["invert_below"] and has(INVERT):
            return item(INVERT)
        if P["beer_from"] <= p < P["beer_to"]:
            if has(BEER):
                return item(BEER)
            if P["steal_beer"] and (a := steal(BEER)) is not None:
                return a
        bar = P["self_below_hp1"] if hp[0] <= 1 else P["self_below"]
        if p < bar:
            return 0
        return shoot_opponent(p >= P["saw_from"])

    def act(self, obs, mask, explore=True):
        obs, mask = np.asarray(obs), np.asarray(mask)
        actions = []
        for o, m in zip(obs, mask):
            a = self._pick(o, m)
            actions.append(a if a is not None and m[a] else super()._pick(o, m))
        return np.array(actions, dtype=np.int64), [{} for _ in range(len(mask))]

    def save(self, path):
        with open(os.path.join(path, "heuristic_plus.json"), "w", encoding="utf-8") as f:
            json.dump({"name": self.name, **self.params}, f)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "heuristic_plus.json"), encoding="utf-8") as f:
            return cls(**json.load(f))


@register("tit_for_tat")
class TitForTatPolicy(HeuristicPlusPolicy):
    """heuristic_plus that shoots back: whenever it shoots (or jams) an opponent, it aims at whoever
    shot at it since its last turn; failing that, at whoever has shot at it most this game (ties:
    more this game, then the nearest), even when a kill elsewhere is on offer. Until someone shoots
    at it, it plays exactly like heuristic_plus. A learner seated with it can find out whether
    leaving it alone pays."""
    tag = "tit_for_tat"

    def __init__(self, name: str = "tit_for_tat", **params):
        super().__init__(name, **{**TIT_FOR_TAT, **params})


# Bots with a personality: heuristic_plus with one opinion turned up, each in its own tag slot,
# so a learner can see who it is facing and learn a reply to the behaviour, not to a rule.
TIT_FOR_TAT = dict(target="attacker")  # answers whoever shot it, before anything else
BULLY = dict(target="weakest")      # always goes after the lowest-HP opponent
KINGSLAYER = dict(target="leader")  # always goes after the opponent with the most HP


@register("bully")
class BullyPolicy(HeuristicPlusPolicy):
    """heuristic_plus that preys on the weak: after any kill on offer, it shoots the opponent
    with the least HP (ties: the bigger threat). Being low on HP next to it is dangerous."""
    tag = "bully"

    def __init__(self, name: str = "bully", **params):
        super().__init__(name, **{**BULLY, **params})


@register("kingslayer")
class KingslayerPolicy(HeuristicPlusPolicy):
    """heuristic_plus that cuts the leader down: after any kill on offer, it shoots the opponent
    with the most HP (ties: the bigger threat, by items and a saw in hand). Being ahead next to
    it is dangerous."""
    tag = "kingslayer"

    def __init__(self, name: str = "kingslayer", **params):
        super().__init__(name, **{**KINGSLAYER, **params})


SURVIVOR = dict(jam="threat", jam_when="always", defend_hp=2, self_below=0.4, self_below_hp1=0.3)


@register("survivor")
class SurvivorPolicy(HeuristicPlusPolicy):
    """heuristic_plus that plays to stay alive: before every shot it jams the biggest threat at the
    table (that seat loses its next turn), not the seat it shoots; when it is the weakest player on
    2 HP or less it jams whoever acts next before ending its turn; and it shoots itself on a chamber
    up to 40% live (30% on 1 HP), keeping its turn and hurting nobody, where heuristic_plus stops at 20%."""
    tag = "survivor"

    def __init__(self, name: str = "survivor", **params):
        super().__init__(name, **{**SURVIVOR, **params})
