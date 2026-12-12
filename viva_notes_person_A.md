# Viva notes — Person A (Env & evaluation, + DQN)

What you own, per `CONTRIBUTING.md` and `docs/sprints.html`:

| File | What it is | Priority for the viva |
|---|---|---|
| `buckshot_env.py` | the game (you know this one) | — |
| `marl/policies/bots.py` | random, heuristic, heuristic_plus, 4 personality bots | **high** |
| `marl/league.py` | who sits in each seat during training; snapshot pool | **high** |
| `marl/evaluate.py` | frozen tournaments + openskill ratings | **high** |
| `behavior.py` | behaviour metrics from the event log (aim, grudge, retaliation...) | **high** |
| `marl/learners/dqn.py`, `marl/replay.py` | Double DQN + replay buffers (moved to you from C in Sprint 1) | **high** |
| `marl/cotrain.py` | Sprint 3: PPO, DQN, NFSP learning at the same tables | **high** |
| `marl/bot_eval.py` | one candidate vs 3 bots, behaviour per bot, hidden tags | medium |
| `marl/warmstart.py` | grow a 109-input network to 148 inputs | medium |
| `marl/grand_tournament.py`, `results/collect.py` | the 60k-game tournament; gathering all results | low |
| `marl/record.py`, `marl/replay_viewer.html`, `scripts/record_demo.py` | replays for the demo | low (but you'll demo it) |

Shared things you should be able to explain because your code leans on them: `marl/types.py` (Transition, Policy, Learner), `marl/runner.py` (`seat_tags`), `marl/policies/nets.py` (`masked_logits`, `silence_tag_inputs`).

---

## 0. Three ideas that tie the whole lane together

1. **Everything is a `Policy`** (`marl/types.py`): it has `name`, `algo`, `learning`, a batched `act(obs, mask, explore)` → `(actions, extras)`, and `save/load`. Bots, learners and frozen snapshots all fit it, so the runner, the league and the tournament never care which one they have. `@register("name")` (in `marl/checkpoint.py`) lets `load_checkpoint` rebuild any of them by name.
2. **Action masking everywhere.** The env gives a 0/1 mask of legal actions. Networks set illegal logits/Q-values to `MASKED = -1e8` (not `-inf`, so no NaNs). Bots read the mask to know what they may do (`m[a]`).
3. **Seat tags.** The last 27 of the 148 observation numbers are, for each of the 3 other seats, a one-hot over 8 identities (`ppo, dqn, nfsp, bully, survivor, heuristic, tit_for_tat, kingslayer`) plus a frozen bit (8+1 = 9 × 3 = 27). Tags are only switched on at **mixed** tables (`runner.seat_tags`); in self-play they are off because every seat is the same learner. `silence_tag_inputs` zeroes the first-layer weights on the tag inputs at creation, so a tag the network has never trained with has **no** effect rather than a random one.

Observation sizes to know: **65** (the table now) + **44** (recent events, since my last turn) = **109** (`OBS_V2`) + **12** (game memory) + **27** (tags) = **148** (`OBS_LEN`). **44** actions.

---

## 1. `marl/policies/bots.py`

### The offset constants at the top
These turn the flat observation/action vectors into named positions, mirroring the env:
- Actions: `0..3` = shoot seat offset (0 = myself, 1..3 = opponents clockwise); `A_ITEM` = use an untargeted item; `A_JAM` = jam an opponent; `A_STEAL` = steal item k from opponent j (with adrenaline); `A_STEAL_JAM` = steal a jammer and jam someone.
- Observation: `PER_PLAYER_OBS = 13` per seat (hp, hp_start, jammed, phones used, 9 item counts); `PUB` = public block (live left, blank left, inverted, sawed, clockwise); `KNOWN` = the 8 shell slots this seat knows (−1 unknown, 0 blank, 1 live); `RECENT` and `MEMORY` = start of the recent-events and game-memory blocks.

### `RandomPolicy`
Uniform over legal actions (`np.flatnonzero(mask)`). The reference implementation of the Policy contract and the floor baseline (wins 0.25 at a 4-player table by definition of chance). `tag = None`: random seats show only their frozen bit.

### `HeuristicPolicy` — the first rule bot
`p_live(o)` is the key helper, worth being able to derive:
- If the chamber is known (`known[0] >= 0`, e.g. after glass) → that value.
- Otherwise: live = live_left − known lives later in the gun; blank likewise; `p = live / (live + blank)`.
- If the chamber is **inverted**, return `1 − p`.

Rules, first match wins: hurt → smoke; unsure → glass (or steal one); sure blank → invert, else shoot self (keeps the turn); sure live → saw (or steal one), shoot the weakest; jammer → jam the strongest; else phone, then shoot self if p < ½ else the weakest.

### `HeuristicPlusPolicy` — the strong bot (tag slot `"heuristic"`)
Built by trying ~50 variants, 3,000 gauntlet games each, in 6 rounds (experiments 05–06). Every rule is a setting in `PLUS_DEFAULTS`, so personalities are just different settings.

Rule order in `_pick`:
1. saw already on the gun → commit, shoot an opponent
2. hurt → cigs, or steal cigs
3. unsure → glass, or steal glass
4. sure blank → invert (own or stolen) and shoot an opponent, else shoot self
5. sure live → shoot an opponent (sawing allowed)
6. unsure → jam (by setting) → phone (only if > 2 shells, else it reveals nothing) → invert if p < 0.5 → beer if 0.25 ≤ p < 0.6 (a risk-free "shoot self") → shoot self if p < 0.2 → otherwise shoot an opponent, sawing first from p ≥ 0.5

`target(dmg)`: **kills first** (any opponent with hp ≤ damage, the biggest threat among them), then by the `target` setting. The default `"score"` = `w_hp·(HP below the healthiest) + w_late·(acts late in turn order) + w_host·(shots it has aimed at me)`. Acting late matters because a late target can't hit back before the others have had their turn.

`shoot_opponent`: never saw for overkill (`hp[t] > 1`); jam the target first (`jam="target"`), so it can't hit back next turn, unless it's a sure kill.

`act()` safety net: if `_pick` returns something illegal or `None`, fall back to the base heuristic's choice. A bot never plays an illegal move.

Biggest measured gains: stealing cigs when hurt (≈0.08 of a place), sawing from 50% live (≈0.05), score targeting (≈0.05), jamming the seat it is about to shoot (≈0.04).

### Personality bots (each heuristic_plus with one setting turned up, each in its own tag slot)
| Bot | Setting | Behaviour |
|---|---|---|
| `TitForTatPolicy` | `target="attacker"` | answers whoever shot it since its last turn (else whoever shot it most this game), **even before taking a kill** |
| `BullyPolicy` | `target="weakest"` | after kills, the lowest-HP opponent |
| `KingslayerPolicy` | `target="leader"` | after kills, the opponent with the most HP |
| `SurvivorPolicy` | `jam="threat", jam_when="always", defend_hp=2, self_below=0.4/0.3` | jams the biggest threat before every shot, defends when weakest, shoots itself on up to 40% live |

`attacker(o, m)` reads `SHOT_ME` from the recent-events block first, then `MEM_SHOT_ME` from game memory.

Held-out bots (only in `bot_eval.py`, never trained against, always untagged): **grudger** (`target="hostile"`), **opportunist** (`target="mixed"`), and the original **heuristic**.

---

## 2. `marl/league.py`

**Purpose:** decide who sits in each seat of each training game, and keep a pool of frozen past selves.

- `freeze(policy, name)`: deep copy via the policy's own `save()` into a temp dir and `load()` back. Works for any registered algo, sets `learning=False`.
- `League(learners, bots, latest, past, bot, max_snapshots, seed)`: the three shares. Defaults 0.5 / 0.4 / 0.1; co-training uses **0.7 / 0.1 / 0.2**.
- `from_config(cfg, learners)`: builds bots by name from `[league]`. A missing table means `latest=1.0`, which is plain self-play.
- `add(policy)`: into the pool; names must be unique; keeps only the newest `max_snapshots` (`del self.pool[:-max]`).
- `snapshot(moves)`: freezes every learner as `"<name>@<moves>"`.
- `seat(seats)` (the core function):
  1. Each seat **independently** draws a kind with probabilities ∝ (latest, past if pool non-empty else 0, bot if bots exist else 0), renormalised. So an unavailable share is spread over the others in proportion.
  2. **At least one "latest" seat per game**: if none was drawn, one random seat is overwritten. A game with no learner produces no training data.
  3. For "latest" with `learner_weights` set (co-training), the learner is chosen by those weights, otherwise uniformly.
- `stats()`: share of seats per kind since the last call, and pool size, for the log.

**Why each share:** latest = the data you learn from; past = protects against cycling and forgetting (you must still beat old selves); bot = a fixed, sane style you must keep beating.

---

## 3. `marl/evaluate.py`

- `Game` dataclass: seats, places, moves, truncated, events.
- `schedule(names, n_games, n_players, seed)`: builds the seatings. Each lineup is played in **every seat rotation** (4 games), so seat-order luck averages out. With more players than seats, the **least-played** players are picked next (fair exposure); with fewer, the table is filled by random repeats.
- `play(seating, policies, seed)`: one game, `act(..., explore=False)` (greedy). **Note: `env.reset(seed=seed)` with no options means tags are off here.** The grand tournament and bot_eval go through the Runner instead, so they do get tags.
- `tournament(players, ...)`: sets everyone `learning=False` for the duration and restores it afterwards (try/finally). Unique names are required.
- `rate(games)`: **openskill PlackettLuce**, updated game by game from finishing places. A player in several seats of one game is rated per seat and averaged. The ordinal (`mu − 3σ`) is the cautious score used to rank.
  - Caveat you raised in the results: with 22 players the ratings depend on game order, so the grand tournament is ranked by **mean place** (± 0.01 over ~11,000 seats), not rating.
- `table`, `print_report`: one row per player (ordinal, mu, sigma, seats, win rate, mean place), plus a behaviour report from `behavior.py`.
- `load_players(paths)`: names each checkpoint after its **run folder** (every self-play PPO is called "ppo-self", so names would clash); the same run twice becomes `run@moves`.

---

## 4. `behavior.py` — the behaviour metrics (expect "how is X computed?")

All of them have the form **observed / expected-by-chance**, so **1.0 = no preference**, > 1 = prefers it, < 1 = avoids it.

- `run_games(policies, n_games, ...)`: plays games with plain functions `fn(obs, mask, rng)` as policies, returning the event logs and who sat where.
- `_bin(p)`: buckets the shooter's p_live (sure blank, ≤⅓, …, sure live) for "how often do you shoot yourself at each risk".
- `summarize(games, labels)` computes:
  - **win rate, mean place** per label; first-mover win rate.
  - **leader / weakest targeting**: over shots at opponents, hit = target is the HP leader (or the weakest), expected = share of opponents who are. **Shots where all opponents have equal HP are left out**, because there HP can't guide the choice and every shot would count as a match, dragging the ratio towards 1.
  - **retaliation**: if someone shot at me since my last turn, is my *first* shot at an opponent this turn at one of them? Expected = (#such shooters) / (#opponents).
  - **grudge**: if one seat has shot at me more than the others this game, do I shoot whoever has shot me the most? Expected = share of opponents tied at the top.
  - **aggression** (who shoots, jams and steals from whom) and **item use per 100 actions**.

`cotrain.shot_stats` and `bot_eval.behaviour` re-implement the same ratios per *opponent identity* ("aim at tit_for_tat" = shots at tit_for_tat's seats ÷ tit_for_tat's share of seats).

---

## 5. `marl/learners/dqn.py` + `marl/replay.py`

**One sentence:** the net predicts, for every action, the final reward of taking it now (Q); after each move it nudges that towards `reward + 0.99 × (best legal Q at my next own turn)`, using a frozen copy (the target net) for the second part.

`DQNPolicy`
- `net = mlp([148, 256, 256, 44])`; `silence_tag_inputs` on the first layer.
- `act`: Q-values → mask illegal → argmax. Epsilon-greedy: with prob ε, a **random legal** action (trick: random scores on legal entries, argmax). `current_epsilon`: 0 when `explore=False` (evaluation is greedy); the learning ε while learning; `frozen_epsilon` (0.05) for frozen snapshots.
- `save/load`: `weights.pt` + `arch.json`.

`epsilon_at(moves, start, end, eps_moves)`: linear decay from 1.0 to 0.05 over the first 1M of its own moves, then flat.

`double_dqn_targets(online, target, r, next_obs, next_mask, terminated, γ)`:
- **Double DQN**: the *online* net **chooses** the next action (argmax over **legal** actions), the *target* net **scores** it. This reduces the over-estimation of plain DQN's `max`.
- `terminated` rows get no look-ahead; **truncated** rows (hit the move limit) **do** bootstrap, because the game didn't really end.
- A row with no legal next action looks ahead to 0, never to the −1e8 mask value.

`DQNLearner`
- `add`: push to the buffer, count moves, update ε.
- `ready`: buffer ≥ `warmup` (20k) **and** ≥ `learn_every` (4,096) new transitions.
- `update`: `new // train_every` gradient steps (4,096 / 64 = **64 steps** per round). Batch 256 ⇒ each transition is used **~4 times** on average (256 / 64). Huber loss (`smooth_l1`), gradient clipping at 10, Adam with lr 1e-4. Target synced every **2,000 steps** (≈ 2,000 × 64 = **128k moves**), and also at step 0, so a run started from a checkpoint (`init_from`) has a matching target. A non-finite loss skips the step instead of poisoning the weights.

`ReplayBuffer`: a ring of fixed numpy arrays (the oldest row is overwritten once full), seeded uniform sampling. Observations are stored as **int8**: every env number is a small whole number, so this is exact and 4× smaller (~400 bytes a transition). `_int8` raises an error if that ever stops being true.

`ReservoirBuffer` (used by C's NFSP): keeps a **uniform sample of the whole run**. Each new row replaces a random slot with probability `capacity / seen`. It stores (obs, mask, action) only, because NFSP's average policy is a classifier imitating best-response actions.

Screen results (experiment 02): 9 settings, 5M moves each, settled win rate vs random. buffer 1M 0.838, **default 0.835 (kept)**, target-500 0.835, lr 3e-5 / target-8000 lower. No setting beat the default by the 1-point bar.

---

## 6. `marl/cotrain.py` (Sprint 3)

- `build_learner(spec, cfg, ...)`: one policy and learner per `[[learner]]` table. Algo settings come from `[ppo]/[dqn]/[nfsp]`, overridable per learner. `init_from` copies weights; for DQN also the target net; for NFSP also `avg_net` and the inner DQN's target.
- `balance_weights(moves, budget, chunk)` = `max(0.1, 1 + (mean − moves)/chunk)`, and 0 once a learner reaches its budget. Example, chunk 200k, moves [1.0M, 1.2M, 1.4M] (mean 1.2M) → weights [2, 1, 0.1]. **Why:** a learner that dies earlier plays fewer moves per game, so it is seated more often until the budgets even out. Everyone trains on exactly 5M of its *own* moves.
- Main loop: each tick, set `league.learner_weights` → `runner.step()` → give each learner its own transitions (cut at its budget) → `update()` when ready. Snapshots every 250k, checkpoints and evals every 1M, all on the **mean** move count.
- `mixed_table_report` + `shot_stats`: 600 greedy games of learners and bots; logs mean place, **aim at each identity**, grudge, retaliation. That aim matrix over training is the "who targets whom" result (PPO's aim at tit_for_tat 1.14 → 0.56; at kingslayer 1.01 → 1.44).
- Config: `configs/cotrain_balanced.toml`; 128 games side by side; league 0.7 / 0.1 / 0.2; 5 bots; started from PPO scratch 8M, DQN default 8M, NFSP s1 8M; DQN/NFSP `eps_start=0.05` (already trained, no fresh exploration). About 1,570 moves/s.

---

## 7. `marl/warmstart.py`

The 39 new inputs (12 memory + 27 tags) are **appended at the end**, so only the first layer reads them. `pad_state_dict` adds 39 **zero** columns to every weight matrix whose input width is 109. The network then computes **exactly** the same outputs as before and learns to use the new inputs when training continues. Checks: the old obs_dim must be 109, and exactly one layer may be padded. Result (experiment 01): the padded 30M PPOs played as before, and 10M more moves gave v3-s1/s2 (2.21/2.22 mean place, level with or slightly ahead of their parents).

---

## 8. `marl/bot_eval.py`

One candidate checkpoint in a random seat, the other 3 seats drawn from bots, 4,000 games, the same tables for every candidate (fixed seed). The candidate is tagged as a learner (`learning=True`), as at the co-training table.
- `make_bots(names, hide_tags)`: training bots via the league; held-out bots always untagged. `--hide-tags name` blanks the identity; `--hide-tags all` also blanks the frozen bit (`frozen_tag=False`).
- `candidates(paths)`: a run folder → the newest checkpoint per learner.
- `behaviour(results, me)`: mean place ± standard error, win rate, leader/weakest targeting, and **aim / grudge / retaliation per bot**.
- This is how experiment 14 separated "reacts to the name" from "reacts to the behaviour": the effects **vanish when tags are hidden** and are absent against held-out bots.

---

## 9. Results tooling and the demo

- `marl/grand_tournament.py`: 15 checkpoints + 7 bots, 4 *different* players drawn per game, 60,000 games, tags on (checkpoints tagged as live learners, bots frozen), greedy. Reports rating, mean place ± se, win rate.
- `results/collect.py`: gathers every experiment's numbers into `results/evaluation.jsonl` (source of `docs/cotrain_results.html`).
- `marl/record.py`: plays frozen players and saves every move (table snapshot + events) as JSON, or bakes it into `replay_viewer.html`. `--live` tags checkpoints as unfrozen learners.
- `scripts/record_demo.py`: the 3 co-trained agents + 1 bot per table, all deterministic (NFSP argmax), 400 games, keeps the 12 with the best interest score → `docs/demo_replay.html`.

---

## 10. Numbers worth having in your head

- Obs 65 → 109 → 148; 44 actions; tags 27 = 3 × (8 + 1).
- Random wins 0.25 at a 4-player table; trained agents vs random 0.82–0.88.
- Budget: **8M moves** (PPO jumps between 5M and 6M, flat to 18M).
- DQN: buffer 200k, batch 256, lr 1e-4, γ 0.99, warmup 20k, 64 steps per 4,096 moves, target every 2,000 steps, ε 1 → 0.05 over 1M.
- Co-training: 5M moves each, league 0.7 / 0.1 / 0.2, snapshots every 250k, 128 tables.
- Before → after (vs training bots): PPO 2.53 → 2.27, DQN 2.52 → 2.23, NFSP 2.72 → 2.35.
- Grand tournament: co-trained DQN **2.29** (best learner), NFSP 2.41, PPO 2.42; heuristic_plus 2.08 tops everything.
- Behaviours: aim at tit_for_tat 1.03 → 0.69 (PPO), aim at kingslayer 1.02 → 1.57 (PPO); with tags hidden both are ≈ 1.0.

---

## 11. Practice questions (answer them out loud)

1. *Why Double DQN rather than DQN?* Plain DQN uses `max` over its own noisy estimates for the target, so it systematically over-estimates. Double DQN picks with the online net and scores with the target net.
2. *Why mask with −1e8, not −inf?* −inf produces NaN in softmax/arithmetic (e.g. 0 × −inf); −1e8 is effectively zero probability and stays finite.
3. *Terminated vs truncated: why treat them differently?* Terminated means the game truly ended for that seat, so the future value is 0. Truncated means we stopped at the move limit and the game would have continued, so we still bootstrap.
4. *Why a replay buffer and a target network?* Consecutive moves are highly correlated; random old samples break that. A frozen target stops the regression target from moving with every step (stability).
5. *Why int8 observations?* Every observation number is a small integer, so int8 is exact and 4× smaller; the check fails loudly if that assumption breaks.
6. *Why does the league always seat at least one learner?* A game with no learning seat produces no transitions: wasted compute.
7. *What are snapshots for?* To avoid strategy cycling and forgetting. The learner has to keep beating its own past versions, not only the current one.
8. *Why play every seat rotation in a tournament?* Seat position (who acts first, turn order) affects results; rotating cancels that out.
9. *Why is a ratio of 1.0 "chance"?* It divides observed hits by the hits you'd expect if targets were picked uniformly among the opponents present.
10. *Why drop equal-HP shots from leader/weakest targeting?* When all opponents have the same HP, every target is both leader and weakest, so those shots would push the ratio towards 1 regardless of the policy.
11. *Why zero the tag weights at start (`silence_tag_inputs`)?* So an identity the net never trained against doesn't inject random behaviour; weights only grow from games where that tag appears.
12. *Why does warm starting not change behaviour?* The new inputs meet zero weights, so the first layer's output (and everything after it) is unchanged.
13. *How did you keep budgets equal in co-training?* `balance_weights`: a learner trailing the mean by 200k moves is seated twice as often; one at budget is benched.
14. *How do you know the agents learned identities, not behaviours?* Their aim at tit_for_tat and kingslayer returned to ≈ 1.0 with tags hidden, and there was no such preference against held-out (untagged) bots.
15. *Why did bots rank so high in the grand tournament?* They are genuinely strong (built and tuned for it), and the co-trained agents leave tit_for_tat alone at every table they share, which helps it.
16. *Why rank by mean place rather than openskill rating?* Sequential openskill updates depend on game order; with 22 players and ~11,000 seats each, mean place (± 0.01) is steadier.
17. *Limitations?* One seed; hiding "all" tags also hides the frozen bit (DQN lost 0.14 from that alone, before co-training); the bot evaluation tables have no other learners.
18. *Why is heuristic_plus's `act` able to fall back?* `_pick` can return `None` or an action that turns out illegal; it falls back to the base heuristic, so the bot never breaks the mask contract.
