"""Checkpoint discovery helpers shared by the M6 experiment scripts (auto-
find "the latest checkpoint in this run dir" etc., so scripts never need a
hardcoded checkpoint filename)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Union

_CKPT_RE = re.compile(r"ckpt_(\d+)\.pt$")


def checkpoint_games(path: Union[str, Path]) -> int:
    m = _CKPT_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"not a checkpoint filename: {path}")
    return int(m.group(1))


def list_checkpoints(run_dir: Union[str, Path]) -> list[Path]:
    """All ckpt_<games>.pt files in run_dir, sorted by games played ascending."""
    run_dir = Path(run_dir)
    ckpts = list(run_dir.glob("ckpt_*.pt"))
    return sorted(ckpts, key=checkpoint_games)


def latest_checkpoint(run_dir: Union[str, Path]) -> Path:
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found in {run_dir}")
    return ckpts[-1]


def pick_dense_then_sparse(paths: list[Path], n: int) -> list[Path]:
    """From a games-ascending list, pick ``n`` checkpoints spaced densely
    near the start and sparsely later (quadratic index spacing), always
    including the first and last."""
    if len(paths) <= n:
        return list(paths)
    last_idx = len(paths) - 1
    idx = sorted({round((i / (n - 1)) ** 2 * last_idx) for i in range(n)})
    i = 0
    while len(idx) < n:
        if i not in idx:
            idx.append(i)
            idx = sorted(idx)
        i += 1
    return [paths[i] for i in idx[:n]]


def _read_metrics_rows(run_dir: Union[str, Path]) -> list[dict]:
    metrics_path = Path(run_dir) / "metrics.csv"
    with metrics_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def total_elapsed_seconds(run_dir: Union[str, Path]) -> float:
    """Final cumulative elapsed_total_s (last metrics.csv row) for a run."""
    rows = _read_metrics_rows(run_dir)
    if not rows:
        raise FileNotFoundError(f"no metrics rows in {Path(run_dir) / 'metrics.csv'}")
    return float(rows[-1]["elapsed_total_s"])


def elapsed_seconds_via_mtime(run_dir: Union[str, Path]) -> float:
    """Wall-clock duration of a run from filesystem timestamps: config.yaml's
    mtime (written right as the run starts, before any checkpoint) to the
    latest checkpoint's mtime. Works even for old runs whose metrics.csv
    predates the elapsed_total_s column (e.g. td_cnn_run1)."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found in {run_dir}")
    start = config_path.stat().st_mtime if config_path.exists() else ckpts[0].stat().st_mtime
    end = ckpts[-1].stat().st_mtime
    return end - start


def checkpoint_elapsed_seconds(run_dir: Union[str, Path]) -> dict[int, float]:
    """{games_played: wall-clock seconds since the run started} for every
    checkpoint, from filesystem mtimes (same start reference as
    elapsed_seconds_via_mtime). Use this -- not the in-code elapsed_s /
    elapsed_total_s metrics.csv columns -- for any wall-clock comparison
    across runs or any per-checkpoint wall-clock x-axis: both training
    loops (c4/agents/td_train.py, c4/agents/az/train.py) reset or
    accumulate their own timer *before* each periodic evaluation block
    (evaluate_omr, play_match vs baselines, ...), so neither logged column
    includes that eval time. Confirmed by comparing to this function's
    output: td_cnn_run1's elapsed_s-cumsum total is ~40 min vs ~82 min
    here; az_run2_long's elapsed_total_s final value is ~589 min vs ~797
    min here. Mtimes capture true elapsed wall-clock, eval included."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found in {run_dir}")
    start = config_path.stat().st_mtime if config_path.exists() else ckpts[0].stat().st_mtime
    return {checkpoint_games(p): p.stat().st_mtime - start for p in ckpts}


def checkpoint_at_elapsed(run_dir: Union[str, Path], target_seconds: float) -> Path:
    """The checkpoint whose cumulative elapsed_total_s is closest to
    ``target_seconds`` (reads metrics.csv, maps games_played -> ckpt file)."""
    run_dir = Path(run_dir)
    rows = _read_metrics_rows(run_dir)
    best_row = None
    best_diff = None
    for row in rows:
        elapsed = row.get("elapsed_total_s")
        if not elapsed:
            continue
        diff = abs(float(elapsed) - target_seconds)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_row = row
    if best_row is None:
        raise FileNotFoundError(f"no usable elapsed_total_s rows in {run_dir / 'metrics.csv'}")
    return run_dir / f"ckpt_{best_row['games_played']}.pt"
