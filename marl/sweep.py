"""Run a queue of training jobs, several at a time (lane B).

    python -m marl.sweep configs/night_ppo.toml

The sweep file lists jobs in priority order; `parallel` of them run at once
and the next one starts as soon as a slot frees up. Each job is a normal
`python -m marl.train` run with extra --set overrides, writing its output to
<store>/<run name>/stdout.log. Jobs whose folder already has a DONE file are
skipped, so re-running the same sweep after a crash or reboot picks up the
rest (unfinished jobs start again from scratch).

Sweep file:
    [sweep]
    base = "configs/selfplay_ppo.toml"
    parallel = 9
    prefix = "lap1-night"
    set = ["run.threads=1"]          # applied to every job

    [[job]]
    name = "base-s0"
    set = ["run.seed=0", "run.total_moves=60_000_000"]
"""
import os
import subprocess
import sys
import time
import tomllib
from datetime import datetime

from marl.train import load_config


def keep_awake():
    """Ask Windows not to idle-sleep while this process runs (released when it exits).
    Changes no settings; a closed lid or choosing Sleep still sleeps."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def stamp():
    return datetime.now().strftime("%H:%M:%S")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], "rb") as f:
        sweep = tomllib.load(f)
    sw = sweep["sweep"]
    store = load_config(sw["base"], sw.get("set", []))["run"]["store"]
    queue = []
    for job in sweep["job"]:
        name = f"{sw['prefix']}-{job['name']}"
        if os.path.exists(os.path.join(store, name, "DONE")):
            print(f"{stamp()} skip {name}: already done", flush=True)
            continue
        queue.append((name, sw.get("set", []) + job.get("set", []) + [f'run.name="{name}"']))
    print(f"{stamp()} {len(queue)} jobs, {sw['parallel']} at a time", flush=True)

    keep_awake()
    running = []  # (name, process, log file, start time)
    while queue or running:
        while queue and len(running) < sw["parallel"]:
            name, sets = queue.pop(0)
            out = os.path.join(store, name)
            if os.path.exists(out):  # unfinished leftovers: keep them aside, start clean
                os.rename(out, f"{out}.unfinished-{datetime.now():%m%d-%H%M%S}")
            os.makedirs(out)
            log = open(os.path.join(store, name, "stdout.log"), "a", encoding="utf-8")
            cmd = [sys.executable, "-m", "marl.train", sw["base"], "--set", *sets]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            running.append((name, proc, log, time.time()))
            print(f"{stamp()} start {name}", flush=True)
        time.sleep(5)
        for item in list(running):
            name, proc, log, t0 = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}), see stdout.log"
                print(f"{stamp()} {status}: {name} after {(time.time() - t0) / 3600:.1f} h", flush=True)
    print(f"{stamp()} sweep finished", flush=True)


if __name__ == "__main__":
    main()
