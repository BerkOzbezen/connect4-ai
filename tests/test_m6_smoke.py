"""Exercise every M6 experiment script's --smoke mode under pytest.

Each script is invoked as a subprocess with --smoke and all output paths
redirected into a pytest tmp_path, so these tests never touch runs/m6,
reports/, runs/az_run2_long, or any other real experiment output. Smoke
mode keeps each one well under a minute (observed: a few seconds each).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def _run(args: list[str], timeout: int = 90) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [PYTHON, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return result


def test_exp_search_scaling_smoke(tmp_path):
    _run(
        [
            "scripts/exp_search_scaling.py",
            "--smoke",
            "--out-csv",
            str(tmp_path / "search_scaling.csv"),
            "--out-fig",
            str(tmp_path / "search_scaling.png"),
        ]
    )
    assert (tmp_path / "search_scaling.csv").exists()


def test_exp_td_linear_diag_smoke(tmp_path):
    _run(
        [
            "scripts/exp_td_linear_diag.py",
            "--smoke",
            "--out-csv",
            str(tmp_path / "td_linear_diag.csv"),
            "--out-fig",
            str(tmp_path / "td_linear_diag.png"),
        ]
    )
    assert (tmp_path / "td_linear_diag.csv").exists()


def test_exp_threats_smoke(tmp_path):
    _run(["scripts/exp_threats.py", "--smoke", "--out-csv", str(tmp_path / "threats.csv")])
    assert (tmp_path / "threats.csv").exists()


def test_exp_errors_smoke(tmp_path):
    _run(
        [
            "scripts/exp_errors.py",
            "--agent",
            "heuristic",
            "--smoke",
            "--out-dir",
            str(tmp_path),
            "--out-md",
            str(tmp_path / "error_examples_heuristic.md"),
        ]
    )
    assert (tmp_path / "error_examples_heuristic.md").exists()
    assert (tmp_path / "errors_heuristic_by_type.csv").exists()


def test_exp_timing_estimate_smoke(tmp_path):
    _run(["scripts/exp_timing_estimate.py", "--smoke", "--out-csv", str(tmp_path / "timing_estimate.csv")])
    assert (tmp_path / "timing_estimate.csv").exists()


def test_exp_final_tournament_smoke(tmp_path):
    _run(["scripts/exp_final_tournament.py", "--smoke", "--out-dir", str(tmp_path)])
    assert (tmp_path / "final_tournament_elo.csv").exists()
    assert (tmp_path / "tournament" / "vs_solver.csv").exists()
    assert (tmp_path / "tournament" / "matches.csv").exists()
    assert (tmp_path / "tournament" / "decision_log.txt").exists()
