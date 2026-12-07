"""Multiplayer Buckshot Roulette as a PettingZoo AEC environment.

Rules follow the decompiled multiplayer scripts (buckshot_src/multiplayer/scripts):
MP_RoundManager, MP_GameStateManager, MP_ShotgunInteraction, MP_ItemInteraction.
One episode = one round: last player standing wins.

Everything an agent sees or targets is seat-relative: offset 0 is the acting
player, offset 1 the next seat clockwise, and so on. One network can therefore
play any seat.

The table always has 4 seats, so observation and action sizes never change.
With 2 or 3 players the extra seats are empty: HP 0, starting HP 0, no items,
never take a turn, and every action aimed at them is masked. To the network
they look like players who are already out (hp_start 0 tells them apart).

Each observation ends with a recent-events block: what every other seat did
since this seat's last turn ended (shots, damage, item uses), plus the shells
spent in that time. Only public information goes in.

Then two seat-identity blocks (v3):
  memory  per other seat, totals for the whole game (not reset each turn):
          shots it aimed at me, damage it did to me, items it stole from me,
          times it jammed me. Lets an agent hold a grudge within a game.
  tags    per other seat, who is sitting there: a one-hot over TAG_NAMES
          (the agent's type, e.g. "ppo" or "dqn") plus a frozen bit (1 = not
          learning: a past snapshot or a bot). Tags are passed to reset() as
          options={"tags": {seat: name}, "frozen": {seat: bool}}; the Runner
          does this from each policy's algo. Seats with no tag are all zeros.
The tag says WHAT a seat is, never which seat number it is, so one network
still plays any seat.
"""
import random

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

SAW, GLASS, JAMMER, CIGS, BEER, PHONE, ADREN, INVERT, REMOTE = range(9)
ITEM_NAMES = ["saw", "glass", "jammer", "cigs", "beer", "phone", "adrenaline", "inverter", "remote"]
N_ITEMS = len(ITEM_NAMES)
MAX_PER_PLAYER = [2, 2, 1, 1, 8, 8, 4, 4, 1]
MAX_ON_TABLE = [32, 32, 1, 32, 32, 32, 32, 32, 2]
HP_RANGE = {2: (3, 4), 3: (4, 5), 4: (3, 5)}
ITEM_RANGE = {2: (2, 4), 3: (3, 5), 4: (3, 4)}
INV_SIZE = 8
MAX_SHELLS = 8
# (live, blank) per load, from MAIN_sequence_batch_array_for_N in mp_main.tscn.
# Drawn without replacement; the deck refills once it runs out (MakeSequenceCopies).
SHELL_BATCHES = {
    2: [(1, 2), (2, 1), (2, 2), (3, 2), (1, 1), (2, 3), (3, 3), (3, 1), (4, 2)],
    3: [(2, 3), (3, 2), (3, 3), (4, 3), (2, 2), (3, 4), (4, 4), (4, 2), (3, 1), (1, 1)],
    4: [(3, 4), (3, 2), (3, 3), (4, 3), (2, 2), (3, 4), (4, 4), (4, 2), (3, 1), (2, 1)],
}
SEATS = 4  # fixed table size; fewer players leave seats empty
UNTARGETED = [SAW, GLASS, CIGS, BEER, PHONE, INVERT, REMOTE]
STEALABLE = [k for k in range(N_ITEMS) if k not in (ADREN, JAMMER)]  # jammer has its own steal actions
PER_PLAYER_OBS = 4 + N_ITEMS  # hp, hp_start, jammed, phones used this load, item counts
# recent events, per other seat: shot self, shot me, shot others, damage to me,
# damage to others, uses of each item
SHOT_SELF, SHOT_ME, SHOT_OTHERS, DMG_ME, DMG_OTHERS = range(5)
RECENT_PER_SEAT = 5 + N_ITEMS
RECENT_OBS = (SEATS - 1) * RECENT_PER_SEAT + 2  # + live, blank shells spent
# game-long memory, per other seat: what that seat did to me this game
MEM_SHOT_ME, MEM_DMG_ME, MEM_STOLE_FROM_ME, MEM_JAMMED_ME = range(4)
MEMORY_PER_SEAT = 4
MEMORY_OBS = (SEATS - 1) * MEMORY_PER_SEAT
# Who sits in a seat. Append new types in a spare slot so the observation size
# stays the same; renaming or reordering breaks every checkpoint.
TAG_NAMES = ["ppo", "dqn", "nfsp", "bully", "survivor", "heuristic", "tit_for_tat", "kingslayer"]
# A seat whose tag is None (the random bot) gets no name, only its frozen bit.
TAG_PER_SEAT = len(TAG_NAMES) + 1  # + frozen bit
TAG_OBS = (SEATS - 1) * TAG_PER_SEAT
BASE_OBS = SEATS * PER_PLAYER_OBS + 5 + MAX_SHELLS  # 65: the table as it is now
OBS_V2 = BASE_OBS + RECENT_OBS                     # 109: everything before seat identity
OBS_LEN = OBS_V2 + MEMORY_OBS + TAG_OBS            # 109 + 12 + 27 = 148
OBS_HIGH = 32


def rank_reward(rank, n):
    """Linear in finishing place: 1st -> +1, last -> -1 (sums to zero over a game)."""
    return 1.0 - 2.0 * (rank - 1) / (n - 1)


class BuckshotMPEnv(AECEnv):
    metadata = {"name": "buckshot_mp_v3", "render_modes": ["ansi"], "is_parallelizable": False}

    def __init__(self, n_players=4, max_steps=500, render_mode=None, log_events=True):
        assert 2 <= n_players <= SEATS
        self.N = n_players  # real players: drives HP, items, remote and rewards
        self.max_steps = max_steps
        self.log_events = log_events  # behaviour log in self.events; see behavior.py
        self.events = []
        self._ev = None  # action event being filled in during step()
        self.render_mode = render_mode
        self.seats = [f"p{i}" for i in range(SEATS)]
        self.possible_agents = self.seats[:self.N]  # seats N.. stay empty

        # action layout (all targets are seat offsets from the acting player)
        O = SEATS - 1                                     # number of other seats
        self.A_SHOOT = 0                                  # 4: shoot offset 0..3 (0 = self)
        self.A_ITEM = self.A_SHOOT + SEATS                # 7: untargeted items
        self.A_JAM = self.A_ITEM + len(UNTARGETED)        # 3: own jammer on offset 1..3
        self.A_STEAL = self.A_JAM + O                     # 21: steal item k from offset j, use it
        self.A_STEAL_JAM = self.A_STEAL + O * len(STEALABLE)  # 9: steal jammer from j, jam t
        self.n_actions = self.A_STEAL_JAM + O * O         # 44

        obs_len = OBS_LEN
        self.action_spaces = {a: spaces.Discrete(self.n_actions) for a in self.possible_agents}
        self.observation_spaces = {
            a: spaces.Dict({
                "observation": spaces.Box(-1, OBS_HIGH, (obs_len,), np.float32),
                "action_mask": spaces.Box(0, 1, (self.n_actions,), np.int8),
            })
            for a in self.possible_agents
        }

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    # ----------------------------------------------------------- seat offsets
    def _rel(self, a, off):
        """The player `off` seats clockwise from `a`."""
        return self.seats[(self.seats.index(a) + off) % SEATS]

    def decode(self, action):
        """Human-readable meaning of an action index (seat offsets, '+1' = next seat CW)."""
        O = SEATS - 1
        if action < self.A_ITEM:
            off = action - self.A_SHOOT
            return "shoot self" if off == 0 else f"shoot +{off}"
        if action < self.A_JAM:
            return f"use {ITEM_NAMES[UNTARGETED[action - self.A_ITEM]]}"
        if action < self.A_STEAL:
            return f"jam +{action - self.A_JAM + 1}"
        if action < self.A_STEAL_JAM:
            j, k = divmod(action - self.A_STEAL, len(STEALABLE))
            return f"steal {ITEM_NAMES[STEALABLE[k]]} from +{j + 1}"
        j, t = divmod(action - self.A_STEAL_JAM, O)
        return f"steal jammer from +{j + 1}, jam +{t + 1}"

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        self.rng = random.Random(seed)
        if seed is not None:
            for i, a in enumerate(self.possible_agents):
                self.action_spaces[a].seed(seed + i)
        self.agents = self.possible_agents[:]
        lo, hi = HP_RANGE[self.N]
        start = self.rng.randint(lo, hi)
        self.hp = {s: start if s in self.agents else 0 for s in self.seats}
        self.hp_start = dict(self.hp)  # cigarettes cap at round-start HP; 0 marks an empty seat
        self.inv = {s: np.zeros(N_ITEMS, int) for s in self.seats}
        self.jammed = {s: False for s in self.seats}  # True only while the skip is still pending
        self.direction = +1  # +1 = CW, -1 = CCW
        self.steps = 0
        self.events = []
        self._ev = None
        self.loads = 0
        self.places = {}  # seat -> finishing place (1 = winner), filled as players die
        # recent[observer][actor]: what actor did since observer's last turn ended
        self.recent = {s: {x: np.zeros(RECENT_PER_SEAT) for x in self.seats} for s in self.seats}
        self.spent = {s: np.zeros(2) for s in self.seats}  # live, blank since observer's last turn
        # memory[observer][actor]: what actor did to observer this whole game
        self.memory = {s: {x: np.zeros(MEMORY_PER_SEAT) for x in self.seats} for s in self.seats}
        self.tags = self._read_tags(options or {})
        self.shell_deck = []
        self._load_shells()
        self._deal_items()

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.agent_selection = self.rng.choice(self.agents)
        self._log(type="start", n_players=self.N, first=self.agent_selection, hp=start,
                  tags={s: list(t) for s, t in self.tags.items()})

    def _read_tags(self, options):
        """seat -> (tag name or None, frozen) from reset options; seats not in `tags` are left out.
        A tag of None (the random bot) sets only the frozen bit."""
        tags, frozen = options.get("tags") or {}, options.get("frozen") or {}
        out = {}
        for s, name in tags.items():
            if s not in self.possible_agents:
                raise ValueError(f"tag for {s!r}, which is not a player seat at this table")
            if name is not None and name not in TAG_NAMES:
                raise ValueError(f"unknown tag {name!r}; add it to TAG_NAMES in a spare slot")
            out[s] = (name, bool(frozen.get(s, False)))
        return out

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = self.agent_selection
        if self.terminations[a] or self.truncations[a]:
            self._was_dead_step(action)
            return
        self._clear_rewards()
        if not self._mask(a)[action]:
            raise ValueError(f"illegal action {action} ({self.decode(action)}) for {a}")
        self.steps += 1
        if self.log_events:
            self._ev = self._action_event(a, action)

        O = SEATS - 1
        keep_turn = True
        if action < self.A_ITEM:
            target = self._rel(a, action - self.A_SHOOT)
            self._note(kind="shoot", target=target)
            keep_turn = self._shoot(a, target)
        elif action < self.A_JAM:
            k = UNTARGETED[action - self.A_ITEM]
            self._note(kind="item", item=ITEM_NAMES[k])
            keep_turn = self._use_item(a, k)
        elif action < self.A_STEAL:
            target = self._rel(a, action - self.A_JAM + 1)
            self._note(kind="jam", item="jammer", target=target)
            self.inv[a][JAMMER] -= 1
            self._seen(a, 5 + JAMMER)
            self._jam(target)
            self.memory[target][a][MEM_JAMMED_ME] += 1
        elif action < self.A_STEAL_JAM:
            j, k = divmod(action - self.A_STEAL, len(STEALABLE))
            k, victim = STEALABLE[k], self._rel(a, j + 1)
            self._note(kind="steal", item=ITEM_NAMES[k], victim=victim)
            self._steal(a, victim, k)
            keep_turn = self._use_item(a, k)  # stolen items are used immediately
        else:
            j, t = divmod(action - self.A_STEAL_JAM, O)
            victim, target = self._rel(a, j + 1), self._rel(a, t + 1)
            self._note(kind="steal_jam", item="jammer", victim=victim, target=target)
            self._steal(a, victim, JAMMER)
            self.inv[a][JAMMER] -= 1
            self._seen(a, 5 + JAMMER)
            self._jam(target)
            self.memory[target][a][MEM_JAMMED_ME] += 1

        ev, self._ev = self._ev, None
        if ev is not None:
            ev["keep_turn"] = bool(keep_turn and self.hp[a] > 0)
            self.events.append(ev)

        alive = self._alive()
        if len(alive) == 1:
            self.rewards[alive[0]] += rank_reward(1, self.N)
            self.places[alive[0]] = 1
            for x in self.agents:
                self.terminations[x] = True
            self._log_end(truncated=False)
        else:
            if not self.shells:  # gun empty -> every living player draws, reload
                self._load_shells()
                self._deal_items()
            if not keep_turn or self.hp[a] == 0:
                self.agent_selection = self._next_turn(a)
            if self.agent_selection != a:  # a's turn is over: its window starts afresh
                self.recent[a] = {x: np.zeros(RECENT_PER_SEAT) for x in self.seats}
                self.spent[a] = np.zeros(2)
            if self.steps >= self.max_steps:
                # survivors tie for the remaining places and share their average reward
                m = len(alive)
                share = sum(rank_reward(r, self.N) for r in range(1, m + 1)) / m
                for x in alive:
                    self.rewards[x] += share
                    self.places[x] = (1 + m) / 2
                for x in self.agents:
                    self.truncations[x] = True
                self._log_end(truncated=True)

        self._accumulate_rewards()
        self._deads_step_first()  # route dead agents through _was_dead_step so they get removed

    # -------------------------------------------------------------- mechanics
    def _shoot(self, a, target):
        shell = self._eject()
        dmg = 2 if self.sawed else 1
        self.sawed = False
        self._note(shell="live" if shell else "blank", damage=dmg if shell else 0)
        if target == a:
            self._seen(a, SHOT_SELF)
        else:
            self._seen(a, SHOT_ME, SHOT_OTHERS, target)
            self.memory[target][a][MEM_SHOT_ME] += 1
        if shell == 1:
            lost = min(dmg, self.hp[target])
            if target != a:
                self._seen(a, DMG_ME, DMG_OTHERS, target, lost)
                self.memory[target][a][MEM_DMG_ME] += lost
            self.hp[target] = max(0, self.hp[target] - dmg)
            if self.hp[target] == 0:
                place = len(self._alive()) + 1  # finished behind everyone still alive
                self.rewards[target] += rank_reward(place, self.N)
                self.terminations[target] = True
                self.places[target] = place
                self._note(killed=target)
        return target == a and shell == 0  # blank on self keeps the turn

    def _use_item(self, a, k):
        self.inv[a][k] -= 1
        self._seen(a, 5 + k)
        if k == SAW:
            self.sawed = True
        elif k == GLASS:
            self.known[a][0] = self.shells[0]
            self._note(revealed={0: self.shells[0]})
        elif k == CIGS:
            before = self.hp[a]
            self.hp[a] = min(self.hp[a] + 1, self.hp_start[a])
            self._note(healed=self.hp[a] - before)
        elif k == BEER:
            self._note(shell="live" if self._eject() else "blank")  # racked, not fired
            return len(self.shells) > 0  # emptying the gun ends the turn
        elif k == PHONE:
            self.phones_used[a] += 1  # public: everyone sees the phone being used
            if len(self.shells) > 2:
                i = self.rng.randint(2, len(self.shells) - 1)
                self.known[a][i] = self.shells[i]
                self._note(revealed={i: self.shells[i]})
        elif k == INVERT:
            self.shells[0] ^= 1
            self.current_inverted ^= True
            for kn in self.known.values():
                if 0 in kn:
                    kn[0] ^= 1
        elif k == REMOTE:
            self.direction *= -1
        return True

    def _seen(self, actor, i, i_other=None, target=None, n=1):
        """Count a public event by `actor` for every other seat. With i_other, `target`
        records it under i and everyone else under i_other (shot me / shot others)."""
        for s in self.seats:
            if s != actor:
                self.recent[s][actor][i if i_other is None or s == target else i_other] += n

    def _jam(self, target):
        self.jammed[target] = True

    def _steal(self, a, victim, k):
        self.inv[a][ADREN] -= 1
        self._seen(a, 5 + ADREN)
        self.inv[victim][k] -= 1
        self.inv[a][k] += 1
        self.memory[victim][a][MEM_STOLE_FROM_ME] += 1

    def _eject(self):
        """Remove the chambered shell. Everyone sees it, so update public counts."""
        shell = self.shells.pop(0)
        for s in self.seats:
            if s != self.agent_selection:
                self.spent[s][1 - shell] += 1  # as everyone saw it come out
        original = shell ^ int(self.current_inverted)
        if original:
            self.pub_live -= 1
        else:
            self.pub_blank -= 1
        self.current_inverted = False
        for a in self.known:
            self.known[a] = {i - 1: s for i, s in self.known[a].items() if i > 0}
        return shell

    def _next_turn(self, cur):
        i = self.seats.index(cur)
        while True:
            i = (i + self.direction) % SEATS
            nxt = self.seats[i]
            if self.hp[nxt] == 0:  # dead or empty seat
                continue
            if self.jammed[nxt]:
                self.jammed[nxt] = False  # skip served: flag clears right away
                self._log(type="skip", seat=nxt)
                continue
            return nxt

    def _load_shells(self):
        if not self.shell_deck:
            self.shell_deck = list(SHELL_BATCHES[self.N])
        live, blank = self.shell_deck.pop(self.rng.randrange(len(self.shell_deck)))
        total = live + blank
        self.shells = [1] * live + [0] * (total - live)
        self.rng.shuffle(self.shells)
        self.pub_live, self.pub_blank = live, total - live  # announced at load
        self.current_inverted = False
        self.known = {s: {} for s in self.seats}
        self.phones_used = {s: 0 for s in self.seats}
        self.sawed = False

    def _deal_items(self):
        lo, hi = ITEM_RANGE[self.N]
        n = self.rng.randint(lo, hi)
        for a in self._alive():
            for _ in range(n):
                if self.inv[a].sum() >= INV_SIZE:
                    break
                pool = [
                    k for k in range(N_ITEMS)
                    if not (k == REMOTE and self.N == 2)
                    and self.inv[a][k] < MAX_PER_PLAYER[k]
                    and sum(self.inv[x][k] for x in self.seats) < MAX_ON_TABLE[k]
                ]
                if pool:
                    self.inv[a][self.rng.choice(pool)] += 1
        self.loads += 1
        self._log(type="reload", load=self.loads, live=self.pub_live, blank=self.pub_blank, items_each=n)

    # ------------------------------------------------------------ event log
    def _log(self, **event):
        if self.log_events:
            self.events.append({"t": self.steps, **event})

    def _note(self, **fields):
        """Add fields to the action event currently being built (no-op when not logging)."""
        if self._ev is not None:
            self._ev.update(fields)

    def _chamber_p_live(self, a):
        """Chance the chamber is live from `a`'s point of view: public counts + own knowledge."""
        kn = self.known[a]
        if 0 in kn:
            return float(kn[0])
        live = self.pub_live - sum(s for i, s in kn.items() if i > 0)  # i > 0: not affected by inverter
        blank = self.pub_blank - sum(1 - s for i, s in kn.items() if i > 0)
        p = live / max(live + blank, 1)
        return 1.0 - p if self.current_inverted else p

    def _action_event(self, a, action):
        """Snapshot of the table just before `a` acts; step() fills in what happened."""
        alive = self._alive()
        top = max(self.hp[s] for s in alive)
        return {
            "type": "action", "t": self.steps, "load": self.loads,
            "actor": a, "action": int(action), "desc": self.decode(action),
            "kind": None, "item": None, "target": None, "victim": None,
            "hp": {s: self.hp[s] for s in alive},
            "leaders": [s for s in alive if self.hp[s] == top],
            "items_held": {s: int(self.inv[s].sum()) for s in alive},
            "live_left": self.pub_live, "blank_left": self.pub_blank,
            "inverted": bool(self.current_inverted), "sawed": bool(self.sawed),
            "known_chamber": int(self.known[a].get(0, -1)),
            "p_live": self._chamber_p_live(a),
            "direction": "CW" if self.direction > 0 else "CCW",
        }

    def _log_end(self, truncated):
        self._log(type="end", truncated=truncated, places=dict(self.places),
                  rewards={s: rank_reward(p, self.N) for s, p in self.places.items()})

    # ------------------------------------------------------------ mask / obs
    def _can_jam(self, t):
        return self.hp[t] > 0 and not self.jammed[t]

    def _mask(self, a):
        m = np.zeros(self.n_actions, np.int8)
        if self.hp[a] == 0:
            return m
        O = SEATS - 1
        for off in range(SEATS):
            m[self.A_SHOOT + off] = self.hp[self._rel(a, off)] > 0
        for j, k in enumerate(UNTARGETED):
            m[self.A_ITEM + j] = self.inv[a][k] > 0 and not (k == SAW and self.sawed)
        jam_ok = [self._can_jam(self._rel(a, t + 1)) for t in range(O)]
        if self.inv[a][JAMMER] > 0:
            for t in range(O):
                m[self.A_JAM + t] = jam_ok[t]
        if self.inv[a][ADREN] > 0:
            for j in range(O):
                v = self._rel(a, j + 1)
                if self.hp[v] == 0:
                    continue
                for s, k in enumerate(STEALABLE):
                    if k == SAW and self.sawed:
                        continue
                    m[self.A_STEAL + j * len(STEALABLE) + s] = self.inv[v][k] > 0
                if self.inv[v][JAMMER] > 0:
                    for t in range(O):
                        m[self.A_STEAL_JAM + j * O + t] = jam_ok[t]
        return m

    def observe(self, agent):
        per_player = []
        for off in range(SEATS):  # self first, then seats clockwise (empty seats are all zeros)
            x = self._rel(agent, off)
            per_player += [self.hp[x], self.hp_start[x], float(self.jammed[x]), self.phones_used[x]]
            per_player += list(self.inv[x])
        known = [-1.0] * MAX_SHELLS
        for i, s in self.known[agent].items():
            if i < MAX_SHELLS:
                known[i] = float(s)
        public = [self.pub_live, self.pub_blank, float(self.current_inverted),
                  float(self.sawed), float(self.direction > 0)]
        recent = []
        for off in range(1, SEATS):
            recent += list(self.recent[agent][self._rel(agent, off)])
        recent += list(self.spent[agent])
        recent = np.minimum(recent, OBS_HIGH)
        memory, tags = [], []
        for off in range(1, SEATS):
            x = self._rel(agent, off)
            memory += list(self.memory[agent][x])
            t = np.zeros(TAG_PER_SEAT)
            if x in self.tags:
                name, frozen = self.tags[x]
                if name is not None:
                    t[TAG_NAMES.index(name)] = 1.0
                t[-1] = float(frozen)
            tags += list(t)
        memory = np.minimum(memory, OBS_HIGH)
        obs = np.array(per_player + public + known + list(recent) + list(memory) + tags, np.float32)
        return {"observation": obs, "action_mask": self._mask(agent)}

    # ---------------------------------------------------------------- helpers
    def _alive(self):
        return [x for x in self.seats if self.hp[x] > 0]

    def render(self):
        lines = [f"turn: {self.agent_selection}  dir: {'CW' if self.direction > 0 else 'CCW'}  "
                 f"shells: {len(self.shells)} (public {self.pub_live}L/{self.pub_blank}B)  "
                 f"saw: {self.sawed}"]
        for a in self.possible_agents:
            items = ", ".join(f"{ITEM_NAMES[k]}x{c}" for k, c in enumerate(self.inv[a]) if c)
            lines.append(f"  {a}: hp {self.hp[a]}/{self.hp_start[a]}"
                         f"{' JAMMED' if self.jammed[a] else ''}  [{items}]")
        out = "\n".join(lines)
        if self.render_mode == "ansi":
            return out
        print(out)

    def close(self):
        pass


def env(**kwargs):
    from pettingzoo.utils import wrappers
    e = BuckshotMPEnv(**kwargs)
    e = wrappers.AssertOutOfBoundsWrapper(e)
    e = wrappers.OrderEnforcingWrapper(e)
    return e
