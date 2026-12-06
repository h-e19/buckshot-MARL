"""Warm start: carry checkpoints trained on the 109-number observation (env v2)
over to the 148-number one (v3: + game memory + seat tags).

    python -m marl.warmstart runs/lap1-night-base-s2            # every checkpoint of a run
    python -m marl.warmstart runs/lap1-night-base-s2/ckpt/ppo-self-30000003
    python -m marl.warmstart runs/lap1-night-* --store runs      # several runs at once

The 39 new numbers are appended at the end of the observation, so only the
first layer changes: it gets 39 extra input columns, all zero. The upgraded
network therefore plays exactly like the old one (the new inputs have no
effect yet) and learns to use them when training continues
(run.init_from = <upgraded checkpoint>).

Output: <store>/<run>-v3/ckpt/<checkpoint>/, plus the run's config.json.
"""
import argparse
import glob
import json
import os
import shutil

import torch

import buckshot_env as B
from marl.checkpoint import META, read_meta

OLD, NEW = B.OBS_V2, B.OBS_LEN


def pad_state_dict(sd, old=OLD, new=NEW):
    """Zero-pad every weight matrix that reads the observation. Returns (state dict, padded keys)."""
    out, padded = {}, []
    for k, w in sd.items():
        if w.ndim == 2 and w.shape[1] == old:
            w = torch.cat([w, torch.zeros(w.shape[0], new - old, dtype=w.dtype)], dim=1)
            padded.append(k)
        out[k] = w
    return out, padded


def upgrade_checkpoint(src, dst):
    """Write an upgraded copy of checkpoint folder `src` to `dst`. Returns dst."""
    meta = read_meta(src)
    if meta["obs_dim"] != OLD:
        raise ValueError(f"{src}: obs_dim {meta['obs_dim']}, expected {OLD} (already upgraded?)")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    shutil.copytree(src, dst)
    wpath = os.path.join(dst, "weights.pt")
    if not os.path.exists(wpath):
        raise ValueError(f"{src}: no weights.pt; this converter handles torch-network checkpoints")
    sd, padded = pad_state_dict(torch.load(wpath, weights_only=True))
    if len(padded) != 1:
        raise ValueError(f"{src}: expected exactly one layer reading the observation, found {padded}")
    torch.save(sd, wpath)
    arch_path = os.path.join(dst, "arch.json")
    if os.path.exists(arch_path):
        with open(arch_path, encoding="utf-8") as f:
            arch = json.load(f)
        arch["obs_dim"] = NEW
        with open(arch_path, "w", encoding="utf-8") as f:
            json.dump(arch, f)
    meta.update(obs_dim=NEW, env_version="buckshot_mp_v3", warm_started_from=os.path.abspath(src))
    with open(os.path.join(dst, META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return dst


def upgrade_run(run_dir, store):
    """Upgrade every checkpoint of a run into <store>/<run>-v3/ckpt/. Returns the new paths."""
    run = os.path.basename(os.path.normpath(run_dir))
    out_run = os.path.join(store, run + "-v3")
    os.makedirs(os.path.join(out_run, "ckpt"), exist_ok=True)
    cfg = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg):
        shutil.copy(cfg, out_run)
    done = []
    for src in sorted(glob.glob(os.path.join(run_dir, "ckpt", "*"))):
        dst = os.path.join(out_run, "ckpt", os.path.basename(src))
        if os.path.exists(os.path.join(src, META)) and not os.path.exists(dst):
            done.append(upgrade_checkpoint(src, dst))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run folders or single checkpoint folders")
    ap.add_argument("--store", default="runs", help="where the upgraded runs go")
    args = ap.parse_args(argv)
    for p in args.paths:
        if os.path.exists(os.path.join(p, META)):  # a single checkpoint
            run = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(p))))
            dst = os.path.join(args.store, run + "-v3", "ckpt", os.path.basename(os.path.normpath(p)))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            print(upgrade_checkpoint(p, dst))
        else:
            paths = upgrade_run(p, args.store)
            print(f"{p}: {len(paths)} checkpoints -> {os.path.join(args.store, os.path.basename(os.path.normpath(p)) + '-v3')}")


if __name__ == "__main__":
    main()
