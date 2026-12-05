# Working on buckshot-MARL

Three people, three laptops, three lanes. The plan is in `docs/sprints.html`; the why is in `docs/training_plan.html`.

## Setup (every laptop)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests
```

All tests must pass before you start work. Python 3.14 is the reference version.

## Lanes and file ownership

| Lane | Owns |
|---|---|
| A: Env & evaluation | `buckshot_env.py`, `behavior.py`, `marl/policies/bots.py`, `marl/evaluate.py`, `marl/league.py` |
| B: Runner & PPO | `marl/runner.py`, `marl/buffers.py`, `marl/policies/nets.py`, `marl/learners/ppo.py`, `marl/train.py`, `configs/` |
| C: DQN, NFSP & Rainbow | `marl/learners/dqn.py`, `marl/learners/nfsp.py`, `marl/learners/rainbow.py`, `marl/replay.py` |
| Shared | `marl/types.py`, `marl/checkpoint.py`, `requirements.txt` |

Edit only your own files. If you need a change in someone else's file, ask them or open an issue.

## The shared contracts

`marl/types.py` (Transition, Policy, Learner) and `marl/checkpoint.py` (checkpoint folder format) are what the lanes agree on. A change to either needs a PR **approved by both other lanes**, and `tests/test_contracts.py` must still pass.

Never hard-code observation or action sizes: read them with `marl.types.env_dims(env)`. The observation grows from 65 to 106 when the recent-events block lands.

## Git

- One branch per person per task: `<lane>/<sprint>-<topic>`, e.g. `a/s1-recent-events`, `b/s1-runner`, `c/s2-rainbow`.
- Small PRs into `main`, one reviewer from another lane.
- `python -m pytest tests` passes before you push.
- No generated files: `runs/`, `wandb/` and weights are ignored.

## Runs and checkpoints

- **W&B:** one shared project. Name runs `<laptop>-<algo>-<date>`, e.g. `lap2-rainbow-2026-12-05`. Compare runs by moves trained, not wall-clock time.
- **Checkpoints:** saved with `marl.checkpoint.save_checkpoint` as `<store>/<run>/<name>-<moves>/` containing `meta.json` plus the policy's own files. Local store is `runs/`; copy finished checkpoints to the shared store so any laptop can load them with `load_checkpoint`.
- New policy classes register with `@register("algo-name")` so checkpoints can be loaded by name.
