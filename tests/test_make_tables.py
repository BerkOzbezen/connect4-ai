"""Tests for scripts/make_tables.py's formatting/parsing helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv

from scripts.make_tables import _fmt, build_master_compact_table, load_ms_per_move_table, write_table  # noqa: E402


def test_fmt_handles_none_and_floats():
    assert _fmt(None) == "-"
    assert _fmt("") == "-"
    assert _fmt(0.123456) == "0.123"
    assert _fmt(7) == "7"
    assert _fmt("text") == "text"


def test_load_ms_per_move_table_merges_search_scaling_and_extra(tmp_path):
    search_scaling = tmp_path / "search_scaling.csv"
    with search_scaling.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "param", "n", "omr_weak_nontrivial", "omr_strong_nontrivial", "ms_per_move"])
        writer.writeheader()
        writer.writerow({"family": "minimax", "param": "6", "n": 10, "omr_weak_nontrivial": 0.9, "omr_strong_nontrivial": 0.8, "ms_per_move": 100.0})
        writer.writerow({"family": "az_mcts", "param": "50", "n": 10, "omr_weak_nontrivial": 0.9, "omr_strong_nontrivial": 0.8, "ms_per_move": 200.0})

    extra = tmp_path / "extra.csv"
    with extra.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "ms_per_move"])
        writer.writeheader()
        writer.writerow({"agent": "random", "ms_per_move": 0.001})

    ms = load_ms_per_move_table(search_scaling_csv=search_scaling, extra_csv=extra)
    assert ms["minimax6"]["ms_per_move"] == 100.0
    assert ms["az_s50"]["ms_per_move"] == 200.0
    assert ms["random"]["ms_per_move"] == 0.001
    assert "GPU bos" in ms["minimax6"]["source"]


def test_build_master_compact_table_groups_by_family_and_sorts_by_elo():
    master_rows = [
        {"agent": "heuristic", "omr_weak_nontrivial": 0.7, "omr_weak_opening": 0.6, "omr_weak_midgame": 0.7,
         "omr_weak_endgame": 0.8, "vs_solver_p1_w": 0, "vs_solver_p1_d": 0, "vs_solver_p1_l": 50,
         "elo": 500.0, "elo_ci_lo": 450.0, "elo_ci_hi": 550.0, "ms_per_move": 0.02},
        {"agent": "az_s200", "omr_weak_nontrivial": 0.93, "omr_weak_opening": 0.9, "omr_weak_midgame": 0.93,
         "omr_weak_endgame": 0.96, "vs_solver_p1_w": 50, "vs_solver_p1_d": 0, "vs_solver_p1_l": 0,
         "elo": 1000.0, "elo_ci_lo": 900.0, "elo_ci_hi": 1100.0, "ms_per_move": 800.0},
        {"agent": "az_s50", "omr_weak_nontrivial": 0.91, "omr_weak_opening": 0.88, "omr_weak_midgame": 0.91,
         "omr_weak_endgame": 0.94, "vs_solver_p1_w": 44, "vs_solver_p1_d": 5, "vs_solver_p1_l": 1,
         "elo": 900.0, "elo_ci_lo": 820.0, "elo_ci_hi": 980.0, "ms_per_move": 230.0},
    ]
    rows = build_master_compact_table(master_rows)
    assert [r["agent"] for r in rows] == ["az_s200", "az_s50", "heuristic"]
    assert rows[0]["aile"] == "AZ"
    assert rows[0]["elo_ci"] == "1000 [900, 1100]"
    assert rows[0]["vs_solver_p1"] == "50/0/0"


def test_write_table_round_trip(tmp_path, monkeypatch):
    import scripts.make_tables as mt

    monkeypatch.setattr(mt, "TABLES_DIR", tmp_path)
    write_table("demo", ["a", "b"], [{"a": 1, "b": 0.5}, {"a": 2, "b": None}])
    assert (tmp_path / "demo.csv").exists()
    assert (tmp_path / "demo.md").exists()
    md = (tmp_path / "demo.md").read_text(encoding="utf-8")
    assert "0.500" in md
    assert "- |" in md or "-" in md
