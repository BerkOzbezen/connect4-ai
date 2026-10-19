"""Smoke-level tests for scripts/make_figures.py: every fig_N function
must run end-to-end and produce a PNG, redirected into tmp_path. Where a
function reads a real M6/M7 CSV by path (figs 4-7), a tiny synthetic CSV
with the right columns is used instead of the real (large) M6 output, so
these stay fast and independent of a completed M6 run. Figs 1/2/3/8 read
real (small, already-on-disk) training run metrics.csv/checkpoints --
there's no tiny substitute for those without faking an entire run
directory, and they're cheap to read."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.make_figures import (  # noqa: E402
    fig_1_learning_curves,
    fig_2_buggy_vs_fixed_case_study,
    fig_3_game_length,
    fig_4_search_scaling,
    fig_5_vs_solver_stacked_bar,
    fig_6_elo_and_heatmap,
    fig_7_threat_phase,
    fig_8_td_linear_weights,
)

_REQUIRED_RUNS = ["runs/td_cnn_run1", "runs/td_linear_run1", "runs/az_run1_long", "runs/az_run2_long"]


def _runs_available() -> bool:
    return all(Path(p, "metrics.csv").exists() for p in _REQUIRED_RUNS)


requires_runs = pytest.mark.skipif(not _runs_available(), reason="M4/M5 training run directories not present")


@requires_runs
def test_fig_1_learning_curves(tmp_path):
    out = tmp_path / "learning_curves.png"
    fig_1_learning_curves(out_path=out)
    assert out.exists()


@requires_runs
def test_fig_2_case_study_smoke(tmp_path):
    out = tmp_path / "case_study.png"
    fig_2_buggy_vs_fixed_case_study(out_path=out, smoke=True)
    assert out.exists()


@requires_runs
def test_fig_3_game_length(tmp_path):
    out = tmp_path / "game_length.png"
    fig_3_game_length(out_path=out)
    assert out.exists()


def test_fig_4_search_scaling(tmp_path):
    in_csv = tmp_path / "search_scaling.csv"
    with in_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "param", "n", "omr_weak_nontrivial", "omr_strong_nontrivial", "ms_per_move"])
        writer.writeheader()
        writer.writerow({"family": "minimax", "param": 2, "n": 100, "omr_weak_nontrivial": 0.8, "omr_strong_nontrivial": 0.7, "ms_per_move": 1.0})
        writer.writerow({"family": "az_mcts", "param": 50, "n": 100, "omr_weak_nontrivial": 0.9, "omr_strong_nontrivial": 0.8, "ms_per_move": 200.0})
    out = tmp_path / "search_scaling.png"
    fig_4_search_scaling(in_csv=in_csv, out_path=out)
    assert out.exists()


def test_fig_5_vs_solver_stacked_bar(tmp_path):
    in_csv = tmp_path / "vs_solver.csv"
    with in_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "win", "draw", "loss"])
        writer.writeheader()
        writer.writerow({"agent": "a", "win": 30, "draw": 10, "loss": 10})
        writer.writerow({"agent": "b", "win": 10, "draw": 10, "loss": 30})
    out = tmp_path / "vs_solver.png"
    fig_5_vs_solver_stacked_bar(in_csv=in_csv, out_path=out)
    assert out.exists()


def test_fig_6_elo_and_heatmap(tmp_path):
    in_csv = tmp_path / "elo_corrected.csv"
    with in_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "elo", "ci_lo", "ci_hi"])
        writer.writeheader()
        writer.writerow({"agent": "random", "elo": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        writer.writerow({"agent": "td_cnn_d1", "elo": 500.0, "ci_lo": 450.0, "ci_hi": 560.0})
    out = tmp_path / "elo.png"
    fig_6_elo_and_heatmap(in_csv=in_csv, out_path=out)
    assert out.exists()


def test_fig_7_threat_phase(tmp_path):
    in_csv = tmp_path / "threat_phase_crosstab.csv"
    with in_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "group", "phase", "n", "omr_weak_nontrivial", "ci_lo", "ci_hi"])
        writer.writeheader()
        for agent in ("heuristic", "minimax6", "td_cnn_d1", "az_s50"):
            for group in ("no_threat", "p1_any", "p2_any"):
                for phase in ("opening", "midgame", "endgame"):
                    writer.writerow({"agent": agent, "group": group, "phase": phase, "n": 10, "omr_weak_nontrivial": 0.7, "ci_lo": 0.5, "ci_hi": 0.9})
    out = tmp_path / "threat_phase.png"
    fig_7_threat_phase(in_csv=in_csv, out_path=out)
    assert out.exists()


@requires_runs
def test_fig_8_td_linear_weights(tmp_path):
    out = tmp_path / "td_linear_weights.png"
    table_csv = tmp_path / "td_linear_weights.csv"
    fig_8_td_linear_weights(out_path=out, table_csv=table_csv)
    assert out.exists()
    assert table_csv.exists()
