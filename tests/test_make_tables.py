"""Tests for scripts/make_tables.py's formatting/parsing helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.make_tables import _fmt, parse_ms_per_move, write_table  # noqa: E402


def test_fmt_handles_none_and_floats():
    assert _fmt(None) == "-"
    assert _fmt("") == "-"
    assert _fmt(0.123456) == "0.123"
    assert _fmt(7) == "7"
    assert _fmt("text") == "text"


def test_parse_ms_per_move(tmp_path):
    log = tmp_path / "decision_log.txt"
    log.write_text(
        "measured ms/move (GPU may be shared...):\n"
        "  az_s200        795.79 ms/move\n"
        "  random           0.00 ms/move\n"
        "estimated round-robin duration at n_openings=30: 4.76 h\n",
        encoding="utf-8",
    )
    ms = parse_ms_per_move(log)
    assert ms == {"az_s200": 795.79, "random": 0.00}


def test_write_table_round_trip(tmp_path, monkeypatch):
    import scripts.make_tables as mt

    monkeypatch.setattr(mt, "TABLES_DIR", tmp_path)
    write_table("demo", ["a", "b"], [{"a": 1, "b": 0.5}, {"a": 2, "b": None}])
    assert (tmp_path / "demo.csv").exists()
    assert (tmp_path / "demo.md").exists()
    md = (tmp_path / "demo.md").read_text(encoding="utf-8")
    assert "0.500" in md
    assert "- |" in md or "-" in md
