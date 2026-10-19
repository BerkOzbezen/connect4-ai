"""Tests for scripts/analyze_per_position.py's Wilson CI helpers and the
threat x phase cross-tab / odd-even-diff aggregation logic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_per_position import odd_even_diff, threat_phase_crosstab, two_proportion_diff_ci, wilson_ci  # noqa: E402


def test_wilson_ci_brackets_the_point_estimate():
    lo, hi = wilson_ci(80, 100)
    assert lo < 0.8 < hi


def test_wilson_ci_handles_zero_n():
    assert wilson_ci(0, 0) == (None, None)


def test_wilson_ci_narrows_with_more_data():
    lo_small, hi_small = wilson_ci(8, 10)
    lo_big, hi_big = wilson_ci(800, 1000)
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_two_proportion_diff_ci_sign_and_zero_n():
    diff, lo, hi = two_proportion_diff_ci(90, 100, 50, 100)
    assert diff == 0.4
    assert lo < 0.4 < hi
    assert two_proportion_diff_ci(0, 0, 5, 10) == (None, None, None)


def _fake_labels():
    # 4 positions: 2 opening (one p1_odd threat, one no_threat), 2 midgame
    # (one p1_even threat, one p1_odd again), none trivial.
    return {
        "a": {"phase": "opening", "trivial_weak": False, "threat": {"p1_odd": True, "p1_even": False, "p1_any": True, "p2_odd": False, "p2_even": False, "p2_any": False, "no_threat": False}},
        "b": {"phase": "opening", "trivial_weak": False, "threat": {"p1_odd": False, "p1_even": False, "p1_any": False, "p2_odd": False, "p2_even": False, "p2_any": False, "no_threat": True}},
        "c": {"phase": "midgame", "trivial_weak": False, "threat": {"p1_odd": False, "p1_even": True, "p1_any": True, "p2_odd": False, "p2_even": False, "p2_any": False, "no_threat": False}},
        "d": {"phase": "midgame", "trivial_weak": True, "threat": {"p1_odd": True, "p1_even": False, "p1_any": True, "p2_odd": False, "p2_even": False, "p2_any": False, "no_threat": False}},
    }


def test_threat_phase_crosstab_excludes_trivial_and_buckets_correctly():
    labels = _fake_labels()
    cache = {
        "a": {"omr_weak": "1"},
        "b": {"omr_weak": "0"},
        "c": {"omr_weak": "1"},
        "d": {"omr_weak": "0"},  # trivial -> excluded
    }
    rows = threat_phase_crosstab(cache, labels, "agent_x")
    by_key = {(r["group"], r["phase"]): r for r in rows}
    assert by_key[("p1_odd", "opening")]["n"] == 1
    assert by_key[("p1_odd", "opening")]["omr_weak_nontrivial"] == 1.0
    assert by_key[("no_threat", "opening")]["n"] == 1
    assert by_key[("no_threat", "opening")]["omr_weak_nontrivial"] == 0.0
    assert by_key[("p1_even", "midgame")]["n"] == 1
    # "d" is trivial and the only p1_odd/midgame entry -> excluded, n=0
    assert by_key[("p1_odd", "midgame")]["n"] == 0


def test_odd_even_diff_computes_both_players():
    labels = _fake_labels()
    cache = {"a": {"omr_weak": "1"}, "b": {"omr_weak": "0"}, "c": {"omr_weak": "1"}, "d": {"omr_weak": "0"}}
    rows = odd_even_diff(cache, labels, "agent_x")
    by_player = {r["player"]: r for r in rows}
    # p1: odd = {a} (hit), even = {c} (hit) -> both 1.0, diff 0
    assert by_player["p1"]["odd_n"] == 1
    assert by_player["p1"]["even_n"] == 1
    assert by_player["p1"]["diff_odd_minus_even"] == 0.0
    # p2: no threats at all in this fixture
    assert by_player["p2"]["odd_n"] == 0
    assert by_player["p2"]["even_n"] == 0
