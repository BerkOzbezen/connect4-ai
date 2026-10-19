"""Tests for c4.eval.checkpoints (checkpoint discovery helpers)."""

from __future__ import annotations

import os
from pathlib import Path

from c4.eval.checkpoints import (
    checkpoint_elapsed_seconds,
    checkpoint_games,
    elapsed_seconds_via_mtime,
    list_checkpoints,
    pick_dense_then_sparse,
)


def test_checkpoint_games_parses_filename():
    assert checkpoint_games(Path("runs/az_run1/ckpt_60000.pt")) == 60000
    assert checkpoint_games("ckpt_128.pt") == 128


def test_list_checkpoints_sorted_ascending(tmp_path):
    for n in (5000, 1000, 3000):
        (tmp_path / f"ckpt_{n}.pt").write_bytes(b"")
    paths = list_checkpoints(tmp_path)
    assert [checkpoint_games(p) for p in paths] == [1000, 3000, 5000]


def test_pick_dense_then_sparse_includes_first_and_last():
    paths = [Path(f"ckpt_{i}.pt") for i in range(100)]
    picked = pick_dense_then_sparse(paths, 8)
    assert len(picked) == 8
    assert picked[0] == paths[0]
    assert picked[-1] == paths[-1]
    # strictly increasing (no duplicate checkpoints)
    assert picked == sorted(set(picked), key=paths.index)


def test_pick_dense_then_sparse_denser_early_than_late():
    paths = [Path(f"ckpt_{i}.pt") for i in range(100)]
    picked_idx = [paths.index(p) for p in pick_dense_then_sparse(paths, 8)]
    gaps = [b - a for a, b in zip(picked_idx, picked_idx[1:])]
    assert gaps[0] <= gaps[-1]


def test_pick_dense_then_sparse_noop_when_not_enough_checkpoints():
    paths = [Path(f"ckpt_{i}.pt") for i in range(3)]
    assert pick_dense_then_sparse(paths, 8) == paths


def test_elapsed_seconds_via_mtime_uses_config_start_and_last_ckpt_end(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 0\n", encoding="utf-8")
    start = 1_700_000_000.0
    os.utime(config_path, (start, start))
    for n, offset in ((1000, 10.0), (5000, 90.0)):
        ckpt = tmp_path / f"ckpt_{n}.pt"
        ckpt.write_bytes(b"")
        os.utime(ckpt, (start + offset, start + offset))
    assert elapsed_seconds_via_mtime(tmp_path) == 90.0


def test_checkpoint_elapsed_seconds_maps_every_checkpoint_to_its_own_mtime(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 0\n", encoding="utf-8")
    start = 1_700_000_000.0
    os.utime(config_path, (start, start))
    for n, offset in ((1000, 10.0), (5000, 90.0)):
        ckpt = tmp_path / f"ckpt_{n}.pt"
        ckpt.write_bytes(b"")
        os.utime(ckpt, (start + offset, start + offset))
    assert checkpoint_elapsed_seconds(tmp_path) == {1000: 10.0, 5000: 90.0}
