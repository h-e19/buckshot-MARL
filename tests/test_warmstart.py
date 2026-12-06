"""Warm start: an upgraded v2 checkpoint must play exactly like the original."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buckshot_env as B  # noqa: E402
from marl.checkpoint import load_checkpoint, read_meta, save_checkpoint  # noqa: E402
from marl.learners.ppo import PPOPolicy  # noqa: E402
from marl.policies.nets import silence_tag_inputs  # noqa: E402
from marl.warmstart import upgrade_checkpoint, upgrade_run  # noqa: E402


def old_checkpoint(tmp_path, moves=10):
    torch.manual_seed(0)
    pol = PPOPolicy("ppo-self", B.OBS_V2, 44, hidden=[32, 32])
    return pol, save_checkpoint(pol, str(tmp_path), "lap1-old/ckpt", moves, B.OBS_V2, 44)


def test_upgraded_checkpoint_plays_the_same(tmp_path):
    old, src = old_checkpoint(tmp_path)
    dst = upgrade_checkpoint(src, str(tmp_path / "new"))
    new = load_checkpoint(dst, obs_dim=B.OBS_LEN, n_actions=44)
    assert read_meta(dst)["env_version"] == "buckshot_mp_v3"
    assert json.load(open(os.path.join(dst, "arch.json")))["obs_dim"] == B.OBS_LEN

    x_old = torch.randn(64, B.OBS_V2)
    x_new = torch.cat([x_old, 5 * torch.rand(64, B.OBS_LEN - B.OBS_V2)], dim=1)  # any memory / tags
    mask = torch.ones(64, 44)
    with torch.no_grad():
        lo, vo = old.net(x_old, mask)
        ln, vn = new.net(x_new, mask)
    assert torch.allclose(lo, ln, atol=1e-6) and torch.allclose(vo, vn, atol=1e-6)


def test_upgrade_run_takes_every_checkpoint(tmp_path):
    for m in (10, 20):
        old_checkpoint(tmp_path, m)
    paths = upgrade_run(str(tmp_path / "lap1-old"), str(tmp_path / "store"))
    assert len(paths) == 2
    assert all(read_meta(p)["obs_dim"] == B.OBS_LEN for p in paths)
    assert upgrade_run(str(tmp_path / "lap1-old"), str(tmp_path / "store")) == []  # already done


def test_new_networks_ignore_tags_until_trained():
    pol = PPOPolicy("p", B.OBS_LEN, 44, hidden=[32, 32])
    w = pol.net.trunk[0].weight
    assert not w[:, B.OBS_LEN - B.TAG_OBS:].any()
    assert w[:, :B.OBS_LEN - B.TAG_OBS].abs().sum() > 0
    x = torch.randn(8, B.OBS_LEN)
    y = x.clone()
    y[:, -B.TAG_OBS:] = torch.rand(8, B.TAG_OBS)
    with torch.no_grad():
        assert torch.allclose(pol.net(x, torch.ones(8, 44))[0], pol.net(y, torch.ones(8, 44))[0])
    lin = torch.nn.Linear(B.OBS_V2, 4)
    before = lin.weight.clone()
    silence_tag_inputs(lin)                      # not a v3 input layer: left alone
    assert torch.equal(lin.weight, before)
