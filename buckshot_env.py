"""Multiplayer Buckshot Roulette as a PettingZoo AEC environment.

Rules follow the decompiled multiplayer scripts (buckshot_src/multiplayer/scripts):
MP_RoundManager, MP_GameStateManager, MP_ShotgunInteraction, MP_ItemInteraction.
One episode = one round: last player standing wins.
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
UNTARGETED = [SAW, GLASS, CIGS, BEER, PHONE, INVERT, REMOTE]
STEALABLE = [k for k in range(N_ITEMS) if k not in (ADREN, JAMMER)]  # jammer has its own steal actions


class BuckshotMPEnv(AECEnv):
    metadata = {"name": "buckshot_mp_v0", "render_modes": ["ansi"], "is_parallelizable": False}

    def __init__(self, n_players=4, max_steps=500, render_mode=None):
        assert 2 <= n_players <= 4
        self.N = n_players
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.possible_agents = [f"p{i}" for i in range(self.N)]

        # action layout
        self.A_SHOOT = 0                                  # N: shoot player i
        self.A_ITEM = self.A_SHOOT + self.N               # 7: untargeted items
        self.A_JAM = self.A_ITEM + len(UNTARGETED)        # N: own jammer on player i
        self.A_STEAL = self.A_JAM + self.N                # 7: steal + use item k (not jammer/adrenaline)
        self.A_STEAL_JAM = self.A_STEAL + len(STEALABLE)  # N: steal jammer, use it on player i
        self.n_actions = self.A_STEAL_JAM + self.N

        # per player (self first): hp, hp_start, jammed, 9 item counts
        obs_len = self.N * (3 + N_ITEMS) + 5 + MAX_SHELLS
        self.action_spaces = {a: spaces.Discrete(self.n_actions) for a in self.possible_agents}
        self.observation_spaces = {
            a: spaces.Dict({
                "observation": spaces.Box(-1, 32, (obs_len,), np.float32),
                "action_mask": spaces.Box(0, 1, (self.n_actions,), np.int8),
            })
            for a in self.possible_agents
        }

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        self.rng = random.Random(seed)
        if seed is not None:
            for i, a in enumerate(self.possible_agents):
                self.action_spaces[a].seed(seed + i)
        self.agents = self.possible_agents[:]
        lo, hi = HP_RANGE[self.N]
        start = self.rng.randint(lo, hi)
        self.hp = {a: start for a in self.agents}
        self.hp_start = dict(self.hp)  # cigarettes cap at round-start HP
        self.inv = {a: np.zeros(N_ITEMS, int) for a in self.agents}
        self.jammed = {a: False for a in self.agents}
        self.jam_checked = {a: False for a in self.agents}
        self.direction = +1  # +1 = CW, -1 = CCW
        self.steps = 0
        self._load_shells()
        self._deal_items()

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.agent_selection = self.rng.choice(self.agents)

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = self.agent_selection
        if self.terminations[a] or self.truncations[a]:
            self._was_dead_step(action)
            return
        self._clear_rewards()
        if not self._mask(a)[action]:
            raise ValueError(f"illegal action {action} for {a}")
        self.steps += 1

        keep_turn = True
        if action < self.A_ITEM:
            keep_turn = self._shoot(a, self.possible_agents[action - self.A_SHOOT])
        elif action < self.A_JAM:
            keep_turn = self._use_item(a, UNTARGETED[action - self.A_ITEM])
        elif action < self.A_STEAL:
            self.inv[a][JAMMER] -= 1
            self._jam(self.possible_agents[action - self.A_JAM])
        elif action < self.A_STEAL_JAM:
            k = STEALABLE[action - self.A_STEAL]
            self._steal(a, k)
            keep_turn = self._use_item(a, k)  # stolen items are used immediately
        else:
            self._steal(a, JAMMER)
            self.inv[a][JAMMER] -= 1
            self._jam(self.possible_agents[action - self.A_STEAL_JAM])

        alive = self._alive()
        if len(alive) == 1:
            self.rewards[alive[0]] += 1.0
            for x in self.agents:
                self.terminations[x] = True
        else:
            if not self.shells:  # gun empty -> every living player draws, reload
                self._load_shells()
                self._deal_items()
            if not keep_turn or self.hp[a] == 0:
                self.agent_selection = self._next_turn(a)
            if self.steps >= self.max_steps:
                for x in self.agents:
                    self.truncations[x] = True

        self._accumulate_rewards()
        self._deads_step_first()  # route dead agents through _was_dead_step so they get removed

    # -------------------------------------------------------------- mechanics
    def _shoot(self, a, target):
        shell = self._eject()
        dmg = 2 if self.sawed else 1
        self.sawed = False
        if shell == 1:
            self.hp[target] = max(0, self.hp[target] - dmg)
            if self.hp[target] == 0:
                self.rewards[target] -= 1.0
                self.terminations[target] = True
        return target == a and shell == 0  # blank on self keeps the turn

    def _use_item(self, a, k):
        self.inv[a][k] -= 1
        if k == SAW:
            self.sawed = True
        elif k == GLASS:
            self.known[a][0] = self.shells[0]
        elif k == CIGS:
            self.hp[a] = min(self.hp[a] + 1, self.hp_start[a])
        elif k == BEER:
            self._eject()
            return len(self.shells) > 0  # emptying the gun ends the turn
        elif k == PHONE:
            if len(self.shells) > 2:
                i = self.rng.randint(2, len(self.shells) - 1)
                self.known[a][i] = self.shells[i]
        elif k == INVERT:
            self.shells[0] ^= 1
            self.current_inverted ^= True
            for kn in self.known.values():
                if 0 in kn:
                    kn[0] ^= 1
        elif k == REMOTE:
            self.direction *= -1
        return True

    def _jam(self, target):
        self.jammed[target], self.jam_checked[target] = True, False

    def _steal(self, a, k):
        victim = next(o for o in self._opponents(a) if self.inv[o][k] > 0)
        self.inv[a][ADREN] -= 1
        self.inv[victim][k] -= 1
        self.inv[a][k] += 1

    def _eject(self):
        """Remove the chambered shell. Everyone sees it, so update public counts."""
        shell = self.shells.pop(0)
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
        i = self.possible_agents.index(cur)
        while True:
            i = (i + self.direction) % self.N
            nxt = self.possible_agents[i]
            if self.hp[nxt] == 0:
                continue
            if self.jammed[nxt] and not self.jam_checked[nxt]:
                self.jam_checked[nxt] = True  # skip exactly one turn
                continue
            self.jammed[nxt] = False
            return nxt

    def _load_shells(self):
        # TODO: swap in the real sequence batches (amount_shell_live/blank in the .tres)
        total = self.rng.randint(2, MAX_SHELLS)
        live = self.rng.randint(1, total - 1)
        self.shells = [1] * live + [0] * (total - live)
        self.rng.shuffle(self.shells)
        self.pub_live, self.pub_blank = live, total - live  # announced at load
        self.current_inverted = False
        self.known = {a: {} for a in self.possible_agents}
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
                    and sum(self.inv[x][k] for x in self.possible_agents) < MAX_ON_TABLE[k]
                ]
                if pool:
                    self.inv[a][self.rng.choice(pool)] += 1

    # ------------------------------------------------------------ mask / obs
    def _jam_targets(self, a):
        return [t for t in self.possible_agents if t != a and self.hp[t] > 0 and not self.jammed[t]]

    def _mask(self, a):
        m = np.zeros(self.n_actions, np.int8)
        if self.hp[a] == 0:
            return m
        for i, t in enumerate(self.possible_agents):
            m[self.A_SHOOT + i] = self.hp[t] > 0
        for j, k in enumerate(UNTARGETED):
            m[self.A_ITEM + j] = self.inv[a][k] > 0 and not (k == SAW and self.sawed)
        jam_targets = self._jam_targets(a)
        if self.inv[a][JAMMER] > 0:
            for t in jam_targets:
                m[self.A_JAM + self.possible_agents.index(t)] = 1
        if self.inv[a][ADREN] > 0:
            opp = self._opponents(a)
            for j, k in enumerate(STEALABLE):
                if k == SAW and self.sawed:
                    continue
                m[self.A_STEAL + j] = any(self.inv[o][k] > 0 for o in opp)
            if any(self.inv[o][JAMMER] > 0 for o in opp):
                for t in jam_targets:
                    m[self.A_STEAL_JAM + self.possible_agents.index(t)] = 1
        return m

    def observe(self, agent):
        me = self.possible_agents.index(agent)
        rot = self.possible_agents[me:] + self.possible_agents[:me]  # self first
        per_player = []
        for x in rot:
            per_player += [self.hp[x], self.hp_start[x], float(self.jammed[x])]
            per_player += list(self.inv[x])
        known = [-1.0] * MAX_SHELLS
        for i, s in self.known[agent].items():
            if i < MAX_SHELLS:
                known[i] = float(s)
        public = [self.pub_live, self.pub_blank, float(self.current_inverted),
                  float(self.sawed), float(self.direction > 0)]
        obs = np.array(per_player + public + known, np.float32)
        return {"observation": obs, "action_mask": self._mask(agent)}

    # ---------------------------------------------------------------- helpers
    def _alive(self):
        return [x for x in self.possible_agents if self.hp[x] > 0]

    def _opponents(self, a):
        return [x for x in self.possible_agents if x != a and self.hp[x] > 0]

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
