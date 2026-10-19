"""Tests for scripts/analyze_tournament.py's pairwise matrix and
opening-balance hypothesis helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.eval.tournament import GameResult  # noqa: E402
from c4.solver import Solver  # noqa: E402
from scripts.analyze_tournament import classify_opening_balance, opening_hypothesis, pairwise_matrix  # noqa: E402


def test_pairwise_matrix_is_symmetric_and_sums_to_games_played():
    results = [
        GameResult("A", "B", "A", 1, 20, ()),
        GameResult("B", "A", "A", 2, 20, ()),
        GameResult("A", "B", None, None, 20, ()),
    ]
    matrix = pairwise_matrix(results, ["A", "B"])
    assert matrix[("A", "B")] == {"w": 2, "d": 1, "l": 0, "n": 3, "score_pct": (2 + 0.5) / 3}
    assert matrix[("B", "A")] == {"w": 0, "d": 1, "l": 2, "n": 3, "score_pct": 0.5 / 3}


def test_classify_opening_balance_empty_board_is_biased():
    # From the empty board, column 3 is a known forced win for player 1
    # (Connect Four is first-player-win) -- not a theoretical draw.
    with Solver() as solver:
        assert classify_opening_balance(solver, ()) == "biased"


def test_opening_hypothesis_groups_by_balance_and_computes_td_score():
    results = [
        GameResult("td_a", "az_a", "td_a", 1, 20, (0, 0)),  # TD win in group X
        GameResult("az_a", "td_a", "az_a", 1, 20, (0, 0)),  # TD loss (td_a is second) in group X
        GameResult("td_a", "az_a", None, None, 20, (1, 1)),  # draw in group Y
        GameResult("minimax2", "heuristic", "minimax2", 1, 20, (1, 1)),  # neither TD nor AZ -> ignored
    ]
    balance = {(0, 0): "biased", (1, 1): "dengeli"}
    rows = opening_hypothesis(results, balance, td_names={"td_a"}, az_names={"az_a"})
    by_group = {r["group"]: r for r in rows}
    assert by_group["biased"]["n_games"] == 2
    assert by_group["biased"]["td_score_pct"] == 0.5  # 1 win + 1 loss
    assert by_group["dengeli"]["n_games"] == 1
    assert by_group["dengeli"]["td_score_pct"] == 0.5  # 1 draw
