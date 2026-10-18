"""Tests for c4.eval.threats: hand-built positions with known threat cells
and known row parity."""

from __future__ import annotations

from c4.board import Board
from c4.eval.threats import classify_position, find_threats, threat_parity


def test_horizontal_threat_is_odd_row():
    # X has row0 (bottom), cols 0,1,2; col3 is an empty threat cell.
    board = Board.from_moves([0, 6, 1, 6, 2, 6])
    assert find_threats(board, 1) == [(0, 3)]
    parity = threat_parity(board, 1)
    assert parity == {"odd": True, "even": False, "any": True}
    # O's filler column (6 played 3 times) incidentally stacks a vertical
    # threat of its own at (3, 6) -- an even-row threat, unrelated to the
    # horizontal pattern under test.
    assert find_threats(board, 2) == [(3, 6)]
    assert threat_parity(board, 2) == {"odd": False, "even": True, "any": True}


def test_vertical_threat_is_even_row():
    # X stacked 3 in column 0 (rows 0,1,2); row 3 (0-based) is the threat.
    board = Board.from_moves([0, 6, 0, 6, 0, 6])
    assert find_threats(board, 1) == [(3, 0)]
    parity = threat_parity(board, 1)
    assert parity == {"odd": False, "even": True, "any": True}


def test_diagonal_threat_is_even_row():
    # Known "/" diagonal setup from test_board.py: X has (0,0),(1,1),(2,2);
    # (3,3) is the empty 4th cell (col 3 confirmed as a winning move).
    board = Board.from_moves([0, 1, 1, 2, 3, 2, 2, 3, 3, 4])
    assert board.is_winning_move(3)
    assert (3, 3) in find_threats(board, 1)
    parity = threat_parity(board, 1)
    assert parity["even"] is True
    assert parity["odd"] is False


def test_no_threats_in_early_game():
    board = Board.from_moves([3, 3])
    assert find_threats(board, 1) == []
    assert find_threats(board, 2) == []
    labels = classify_position(board)
    assert labels["no_threat"] is True
    assert labels["p1_any"] is False
    assert labels["p2_any"] is False


def test_classify_position_flags_match_threat_parity():
    # classify_position() must be a faithful flattening of threat_parity()
    # for both players, whatever the position.
    board = Board.from_moves([0, 6, 1, 6, 2, 6])
    labels = classify_position(board)
    p1 = threat_parity(board, 1)
    p2 = threat_parity(board, 2)
    assert (labels["p1_odd"], labels["p1_even"], labels["p1_any"]) == (p1["odd"], p1["even"], p1["any"])
    assert (labels["p2_odd"], labels["p2_even"], labels["p2_any"]) == (p2["odd"], p2["even"], p2["any"])
    assert labels["no_threat"] == (not p1["any"] and not p2["any"])
    assert labels["no_threat"] is False  # both players do have threats here
