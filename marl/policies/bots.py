"""Non-learning policies, owned by lane A.

RandomPolicy is the reference implementation of the Policy contract and the
first baseline opponent. HeuristicPolicy plays by fixed rules and is the
baseline every learner has to beat. TitForTatPolicy is the heuristic that
shoots back, for testing whether learners respond to retaliation.
"""
import json
import os

import numpy as np

from buckshot_env import (BASE_OBS, CIGS, GLASS, INVERT, MAX_SHELLS, MEM_SHOT_ME, MEMORY_PER_SEAT,
                          OBS_V2, PER_PLAYER_OBS, PHONE, RECENT_PER_SEAT, SAW, SEATS, SHOT_ME,
                          STEALABLE, UNTARGETED)
from marl.checkpoint import register

# action layout, as in BuckshotMPEnv.__init__
A_ITEM = SEATS
A_JAM = A_ITEM + len(UNTARGETED)
A_STEAL = A_JAM + SEATS - 1
# observation layout, as in BuckshotMPEnv.observe
PUB = SEATS * PER_PLAYER_OBS        # live left, blanks left, inverted, sawed, clockwise
KNOWN = PUB + 5                     # MAX_SHELLS slots: -1 unknown, 0 blank, 1 live
RECENT = BASE_OBS                   # per other seat, since my last turn: RECENT_PER_SEAT counts
MEMORY = OBS_V2                     # per other seat, this game: MEMORY_PER_SEAT counts


@register("random")
class RandomPolicy:
    """Picks uniformly among legal actions."""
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


@register("tit_for_tat")
class TitForTatPolicy(HeuristicPolicy):
    """The heuristic bot, except that it shoots back.

    Whenever the heuristic would shoot or jam an opponent, it aims instead at
    whoever shot at it since its last turn; failing that, at whoever has shot at
    it most this game (ties: the one who did so more this game, then the nearest).
    Until someone shoots at it, it plays exactly like the heuristic. A learner
    seated with it can find out whether leaving it alone pays.
    """

    def __init__(self, name: str = "tit_for_tat"):
        super().__init__(name)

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

    def _pick(self, o, m):
        a = super()._pick(o, m)
        t = self.attacker(o, m)
        if t is None:
            return a
        if 1 <= a < SEATS:                               # shooting an opponent
            return t
        if A_JAM <= a < A_STEAL and m[A_JAM + t - 1]:    # jamming an opponent
            return A_JAM + t - 1
        return a
