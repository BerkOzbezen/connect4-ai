"""Tests for demo/win_estimate.py (M8.5): the win-probability indicator's
pure percentage computation, exercised against REAL agent analysis on
hand-crafted positions (not synthetic numbers) so these also catch
regressions in demo/agents_registry.py's analysis plumbing.
"""

from __future__ import annotations

import pytest

from c4.board import Board
from demo import agents_registry
from demo.win_estimate import compute_win_pct, lock_result_pct

# Player 2 (mover) has an immediate win at column 3.
ONE_MOVE_WIN_FOR_MOVER = "6061625"
# Player 1 (mover) has an immediate win at column 3 (from test_demo_api.py's
# win-detection fixture).
ONE_MOVE_WIN_FOR_P1 = "061626"
# Player 2 (mover) faces an unstoppable double threat: player 1 has an open
# three at row 0, cols 1-3, with BOTH col 0 and col 4 playable -- verified
# directly against Board.is_winning_move_for_opponent below, and that EVERY
# legal reply for the mover still leaves the opponent an immediate win.
DOUBLE_THREAT_AGAINST_MOVER = "16263"


def test_one_move_win_for_mover_is_confident():
    board = Board.from_moves(ONE_MOVE_WIN_FOR_MOVER)
    assert board.current_player == 2
    assert board.is_winning_move(3)

    move, _, analysis = agents_registry.select_move_with_analysis("az_s50", board)
    result = compute_win_pct(analysis, move)
    assert result is not None
    assert result["primary_pct"] > 90, result


def test_double_threat_against_mover_is_low_confidence():
    board = Board.from_moves(DOUBLE_THREAT_AGAINST_MOVER)
    assert board.current_player == 2
    # Sanity-check the construction itself: no escape for the mover.
    assert all(
        any(board.play(m).is_winning_move(c) for c in board.play(m).legal_moves())
        for m in board.legal_moves()
    )

    move, _, analysis = agents_registry.select_move_with_analysis("az_s50", board)
    result = compute_win_pct(analysis, move)
    assert result is not None
    assert result["primary_pct"] < 10, result


def test_perspective_follows_whichever_player_was_analyzed():
    """No special-casing by player number/color: analyzing a position where
    PLAYER 1 (not player 2) is about to win still yields a confident result,
    because analyze()'s own negamax convention (not this function) is what
    determines "whose perspective" -- this is what lets the demo reuse the
    exact same function for the red side's analysis in demo mode."""
    board = Board.from_moves(ONE_MOVE_WIN_FOR_P1)
    assert board.current_player == 1
    assert board.is_winning_move(3)

    move, _, analysis = agents_registry.select_move_with_analysis("az_s50", board)
    result = compute_win_pct(analysis, move)
    assert result is not None
    assert result["primary_pct"] > 90, result


def test_search_kind_uses_selected_moves_own_q():
    board = Board.from_moves(ONE_MOVE_WIN_FOR_MOVER)
    move, _, analysis = agents_registry.select_move_with_analysis("minimax6", board)
    assert analysis["kind"] == "search"
    assert move == 3

    result = compute_win_pct(analysis, move)
    assert result is not None
    assert result["secondary_pct"] is None
    assert result["primary_pct"] > 90, result


def test_az_mcts_has_a_secondary_raw_value_line():
    board = Board.from_moves(ONE_MOVE_WIN_FOR_MOVER)
    _, _, analysis = agents_registry.select_move_with_analysis("az_s50", board)
    assert analysis["kind"] == "az_mcts"
    result = compute_win_pct(analysis, None)
    assert result["secondary_pct"] is not None


def test_none_kind_has_no_result():
    board = Board.from_moves(ONE_MOVE_WIN_FOR_MOVER)
    _, _, analysis = agents_registry.select_move_with_analysis("random", board)
    assert compute_win_pct(analysis, None) is None


@pytest.mark.parametrize(
    "result,analyzed_is_p1,expected",
    [
        ("draw", True, 50),
        ("draw", False, 50),
        ("p1", True, 100),
        ("p1", False, 0),
        ("p2", True, 0),
        ("p2", False, 100),
    ],
)
def test_lock_result_pct(result, analyzed_is_p1, expected):
    assert lock_result_pct(result, analyzed_is_p1) == expected
