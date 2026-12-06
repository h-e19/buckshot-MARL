# Configs

One TOML file per experiment. Lane B owns the format (`marl/train.py`).

| file | what |
|---|---|
| `selfplay_ppo.toml` | PPO self-play against the league |
| `selfplay_dqn.toml` | DQN self-play against the league, same setup |
| `dqn_screen.toml` | 9-run DQN tuning screen, for `python -m marl.sweep` |
| `selfplay_nfsp.toml` | NFSP self-play (DQN best response + average policy), same setup |
| `nfsp_screen.toml` | 5-run NFSP tuning screen over `eta` and reservoir size |

Override any value from the command line:

    python -m marl.train configs/selfplay_dqn.toml --set run.seed=2 run.name="dqn-s2" dqn.lr=3e-4

A sweep file lists jobs, each a `marl.train` run with extra `--set` values; see `marl/sweep.py`.
