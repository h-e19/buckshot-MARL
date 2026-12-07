# Configs

One TOML file per experiment. Lane B owns the format (`marl/train.py`).

| file | what |
|---|---|
| `selfplay_ppo.toml` | PPO self-play against the league |
| `selfplay_dqn.toml` | DQN self-play against the league, same setup |
| `dqn_screen.toml` | 9-run DQN tuning screen, for `python -m marl.sweep` |
| `selfplay_nfsp.toml` | NFSP self-play (DQN best response + average policy), same setup |
| `nfsp_screen.toml` | 10-run NFSP tuning screen over `eta`, average-policy lr/batch, and reservoir size |
| `selfplay_rainbow.toml` | Rainbow self-play (DQN + distributional, dueling, noisy, 3-step, prioritised replay), same setup |

Override any value from the command line:

    python -m marl.train configs/selfplay_dqn.toml --set run.seed=2 run.name="dqn-s2" dqn.lr=3e-4

A sweep file lists jobs, each a `marl.train` run with extra `--set` values; see `marl/sweep.py`.

The NFSP screen is pinned to `parallel = 4` for the 4-core laptop. On another machine,
`scripts/bench_parallel.py` measures 1/2/4/6 jobs, writes the best count into the sweep's
`parallel`, and starts the screen:

    python scripts/bench_parallel.py --sweep

The 10-run screen finished: the defaults held (η 0.1, avg lr 1e-4, avg batch 256,
reservoir 1M). No change beat them by the ~1 point bar; the results are in
`docs/sprints.html` (Sprint 2). The 30M-move seed 1 and 2 runs are still to do.
