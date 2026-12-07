"""Runner: plays many games side by side and turns them into Transitions.

How it works
    The env asks one seat at a time. When a seat acts, the runner can't build
    its learning example yet: the result only exists once the same seat is
    asked again (or its game ends). So each seat has one *pending* move, which
    is closed into a Transition the next time that seat is visited.

    Each tick, every game advances to the next seat that needs a decision.
    Rows are grouped by policy and each policy gets ONE batched act() call.

Seating
    policies=[p]               self-play: p sits in every seat
    policies=[a, b, c, d]      one per seat, reshuffled every game (if shuffle)
    The same object may appear more than once (e.g. [ppo, ppo, rnd, rnd]).
    seater=league.seat         called with the seats at every new game, returns
                               {seat: policy}; `policies` is then ignored
    At mixed tables each seat is tagged in the observation with who sits
    there (seat_tags); in self-play tags stay off.

Assumption about the env: rewards arrive only when a seat's game ends (rank
reward), and last() returns that total. tests/test_runner.py checks it.
"""
from dataclasses import dataclass, field

import numpy as np

import buckshot_env as B
from marl.types import Transition


def seat_tags(seating):
    """Reset options telling each seat who sits where: the policy's `tag` if it sets one (None =
    no name, e.g. the random bot), else its algo ("ppo", "dqn", ...); frozen = not learning, unless the
    policy sets `frozen_tag` (bot_eval uses that to blank a seat completely)."""
    return {
        "tags": {s: p.tag if hasattr(p, "tag") else getattr(p, "algo", None) for s, p in seating.items()},
        "frozen": {s: getattr(p, "frozen_tag", not getattr(p, "learning", False)) for s, p in seating.items()},
    }


@dataclass
class GameResult:
    game_id: int
    seats: dict           # seat -> policy name
    places: dict          # seat -> finishing place (1 = winner; ties share the average)
    moves: int
    truncated: bool
    events: list | None = None  # the env's behaviour log, only when the runner has log_events=True


@dataclass
class _Pending:
    obs: np.ndarray
    mask: np.ndarray
    action: int = -1
    extras: dict = field(default_factory=dict)


class Runner:
    def __init__(self, policies, n_games=64, n_players=4, shuffle=True, explore=True,
                 seed=0, max_steps=500, log_events=False, seater=None):
        if seater is None and len(policies) not in (1, n_players):
            raise ValueError(f"give 1 policy (self-play) or {n_players} (one per seat), got {len(policies)}")
        self.policies = list(policies)
        self.seater = seater
        self.n_players = n_players
        self.shuffle = shuffle
        self.explore = explore
        self.rng = np.random.default_rng(seed)
        self.envs = [B.BuckshotMPEnv(n_players=n_players, max_steps=max_steps, log_events=log_events)
                     for _ in range(n_games)]
        self.next_game_id = 0
        self.game_ids = [0] * n_games
        self.seating = [dict() for _ in range(n_games)]  # per game: seat -> policy
        self.pending = [dict() for _ in range(n_games)]  # per game: seat -> _Pending
        self.waiting = [None] * n_games                  # per game: seat that needs an action now
        self.cut = [False] * n_games                     # per game: hit the move limit
        self.results: list[GameResult] = []              # finished games since last pop_results()
        self._out: dict[str, list[Transition]] = {}
        for g in range(n_games):
            self._new_game(g)

    # ------------------------------------------------------------------ public
    def step(self) -> dict[str, list[Transition]]:
        """Every game makes one move. Returns new transitions of learning policies, by policy name."""
        groups: dict[int, tuple] = {}  # id(policy) -> (policy, [game indices])
        for g in range(len(self.envs)):
            seat = self.waiting[g]
            pol = self.seating[g][seat]
            groups.setdefault(id(pol), (pol, []))[1].append(g)

        for pol, games in groups.values():
            obs = np.stack([self.pending[g][self.waiting[g]].obs for g in games])
            mask = np.stack([self.pending[g][self.waiting[g]].mask for g in games])
            actions, extras = pol.act(obs, mask, explore=self.explore)
            for g, a, ex in zip(games, actions, extras):
                p = self.pending[g][self.waiting[g]]
                p.action, p.extras = int(a), ex
                self.envs[g].step(int(a))
                self._advance(g)

        out, self._out = self._out, {}
        return out

    def run(self, n_ticks: int) -> dict[str, list[Transition]]:
        """Several steps; transitions merged per policy name."""
        out: dict[str, list[Transition]] = {}
        for _ in range(n_ticks):
            for name, ts in self.step().items():
                out.setdefault(name, []).extend(ts)
        return out

    def pop_results(self) -> list[GameResult]:
        res, self.results = self.results, []
        return res

    # ----------------------------------------------------------------- private
    def _new_game(self, g):
        env = self.envs[g]
        game_seed = int(self.rng.integers(2**31))
        self.game_ids[g] = self.next_game_id
        self.next_game_id += 1
        seats = env.possible_agents
        if self.seater is not None:
            self.seating[g] = dict(self.seater(seats))
            mixed = len({id(p) for p in self.seating[g].values()}) > 1
        else:
            pols = self.policies * len(seats) if len(self.policies) == 1 else list(self.policies)
            if self.shuffle:
                pols = [pols[i] for i in self.rng.permutation(len(pols))]
            self.seating[g] = dict(zip(seats, pols))
            mixed = len(self.policies) > 1
        # Self-play: every seat is the same learner, so a tag would say nothing. Leave tags
        # off there; they matter (and get learned) only at mixed tables.
        env.reset(seed=game_seed, options=seat_tags(self.seating[g]) if mixed else None)
        self.pending[g] = {}
        self.cut[g] = False
        self._advance(g)

    def _advance(self, g):
        """Close pending moves and route finished seats until a living seat must act."""
        env = self.envs[g]
        while True:
            if not env.agents:  # every seat has been told its result: game over
                self.results.append(GameResult(
                    game_id=self.game_ids[g], seats={s: p.name for s, p in self.seating[g].items()},
                    places=dict(env.places), moves=env.steps,
                    truncated=self.cut[g], events=list(env.events) if env.log_events else None))
                self._new_game(g)
                return
            seat = env.agent_selection
            obs, reward, term, trunc, _ = env.last()
            o, m = obs["observation"], obs["action_mask"]
            prev = self.pending[g].pop(seat, None)
            if prev is not None:
                self._emit(g, seat, prev, reward, o, m, term, trunc)
            if term or trunc:
                self.cut[g] |= bool(trunc and not term)
                env.step(None)
                continue
            self.pending[g][seat] = _Pending(o, m)
            self.waiting[g] = seat
            return

    def _emit(self, g, seat, prev, reward, o, m, term, trunc):
        pol = self.seating[g][seat]
        if not pol.learning:
            return
        self._out.setdefault(pol.name, []).append(Transition(
            obs=prev.obs, mask=prev.mask, action=prev.action, reward=float(reward),
            next_obs=o, next_mask=np.zeros_like(m) if term else m,
            terminated=bool(term), truncated=bool(trunc and not term),
            game_id=self.game_ids[g], seat=seat, extras=prev.extras))
