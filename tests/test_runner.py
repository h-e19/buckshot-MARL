"""Runner tests: transitions must chain correctly per seat, carry the right rewards and endings."""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from marl.policies.bots import RandomPolicy  # noqa: E402
from marl.runner import Runner  # noqa: E402
from marl.types import env_dims  # noqa: E402


def learning_random(name, seed):
    p = RandomPolicy(name=name, seed=seed)
    p.learning = True  # pretend it learns so the runner emits its transitions
    return p


def collect(policies, ticks=3000, n_players=4, n_games=16, max_steps=500):
    r = Runner(policies, n_games=n_games, n_players=n_players, seed=0, max_steps=max_steps)
    out = r.run(ticks)
    return r, out, r.pop_results()


def chains(transitions):
    by = defaultdict(list)
    for t in transitions:
        by[(t.game_id, t.seat)].append(t)
    return by


def test_selfplay_chains_are_consistent():
    r, out, results = collect([learning_random("rnd", 1)])
    ts = out["rnd"]
    assert len(results) > 50 and len(ts) > 1000
    for (gid, seat), chain in chains(ts).items():
        for a, b in zip(chain, chain[1:]):
            assert np.array_equal(a.next_obs, b.obs), "next_obs must be the seat's next own view"
            assert not (a.terminated or a.truncated), "only a chain's last move can end it"
            assert a.reward == 0.0, "rewards only arrive when the seat's game ends"
        for t in chain:
            assert t.mask[t.action] == 1
            assert (len(t.obs), len(t.mask)) == env_dims(B.BuckshotMPEnv())


def test_final_rewards_match_places_and_sum_to_zero():
    for n in (2, 3, 4):
        r, out, results = collect([learning_random("rnd", n)], ticks=2000, n_players=n)
        finished = {res.game_id: res for res in results}
        by = chains(out["rnd"])
        ended = defaultdict(dict)  # game_id -> seat -> final transition
        for (gid, seat), chain in by.items():
            if chain[-1].terminated or chain[-1].truncated:
                ended[gid][seat] = chain[-1]
        checked = 0
        for gid, last in ended.items():
            if gid not in finished or len(last) < n:
                continue  # unfinished game, or a seat died before ever moving
            res = finished[gid]
            assert abs(sum(t.reward for t in last.values())) < 1e-9
            if not res.truncated:
                for seat, t in last.items():
                    assert t.terminated and not t.next_mask.any()
                    assert abs(t.reward - B.rank_reward(res.places[seat], n)) < 1e-9
            checked += 1
        assert checked > 20


def test_truncation_is_not_termination():
    r, out, results = collect([learning_random("rnd", 3)], ticks=400, max_steps=20)
    assert any(res.truncated for res in results)
    ends = [t for t in out["rnd"] if t.truncated]
    assert ends and all(not t.terminated and t.next_mask.any() for t in ends)


def test_only_learning_policies_emit_and_seats_shuffle():
    learner = learning_random("learner", 4)
    others = [RandomPolicy(name=f"bot{i}", seed=i) for i in range(3)]
    r, out, results = collect([learner] + others, ticks=1500)
    assert set(out) == {"learner"}
    learner_seats = {next(s for s, n in res.seats.items() if n == "learner") for res in results}
    assert learner_seats == {"p0", "p1", "p2", "p3"}


def test_one_act_call_per_policy_per_tick():
    calls = []

    class Counting(RandomPolicy):
        def act(self, obs, mask, explore=True):
            calls.append(len(obs))
            return super().act(obs, mask, explore)

    r = Runner([Counting(seed=0)], n_games=32, seed=0)
    r.run(10)
    assert calls == [32] * 10


def tags_seen(obs):
    """Which TAG_NAMES (and frozen bits) the acting seat sees on the 3 other seats."""
    t = obs[-B.TAG_OBS:].reshape(B.SEATS - 1, B.TAG_PER_SEAT)
    return [(B.TAG_NAMES[int(np.argmax(row[:-1]))] if row[:-1].any() else None, bool(row[-1])) for row in t]


def test_mixed_table_is_tagged_and_selfplay_is_not():
    learner = learning_random("learner", 4)
    learner.tag = "ppo"                      # a policy may name its tag; else its algo is used
    others = [RandomPolicy(name=f"bot{i}", seed=i) for i in range(3)]
    _, out, _ = collect([learner] + others, ticks=200)
    for t in out["learner"][:50]:
        assert sorted(tags_seen(t.obs)) == [(None, True)] * 3   # random bots: no name, frozen bit only

    _, out, _ = collect([learning_random("self", 1)], ticks=200)
    assert not any(t.obs[-B.TAG_OBS:].any() for t in out["self"])


def test_learning_copies_are_tagged_unfrozen():
    a = learning_random("a", 1)
    _, out, _ = collect([a, a, RandomPolicy(name="r1", seed=2), RandomPolicy(name="r2", seed=3)], ticks=300)
    seen = {tuple(sorted(tags_seen(t.obs))) for t in out["a"]}
    # "a" is a RandomPolicy (tag None: no name); it learns, so its copy is not frozen
    assert seen == {((None, False), (None, True), (None, True))}
