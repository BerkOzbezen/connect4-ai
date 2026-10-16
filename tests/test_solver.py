"""Tests for c4.solver.Solver (the Pascal Pons solver wrapper).

Uses a single persistent solver subprocess for the whole module (the
wrapper is explicitly designed around a long-lived process).
"""

from __future__ import annotations

import random

import pytest

from c4.board import WIDTH, Board
from c4.solver import Solver


@pytest.fixture(scope="module")
def solver():
    with Solver() as s:
        yield s


def _random_nonterminal_board(rng: random.Random, max_moves: int = 41) -> Board:
    """A board reached by a random playout, guaranteed not terminal."""
    while True:
        board = Board.empty()
        target = rng.randint(0, max_moves)
        for _ in range(target):
            if board.is_terminal():
                break
            board = board.play(rng.choice(board.legal_moves()))
        if not board.is_terminal():
            return board


def test_empty_board_known_theoretical_result(solver):
    # Well-known Connect Four result: first player wins by playing the
    # center column; the two columns next to it are theoretical draws.
    scores = solver.analyze(Board.empty())
    assert scores[3] > 0
    assert scores[2] == 0
    assert scores[4] == 0
    for col in (0, 1, 5, 6):
        assert scores[col] < 0


def test_best_moves_matches_immediate_win(solver):
    board = Board.from_moves([0, 6, 1, 6, 2, 6])  # column 3 wins immediately
    assert board.is_winning_move(3)
    assert 3 in solver.best_moves(board)
    assert solver.outcome(board) == 1


def test_analyze_unplayable_matches_legal_moves(solver):
    rng = random.Random(1)
    for _ in range(200):
        board = _random_nonterminal_board(rng)
        scores = solver.analyze(board)
        legal = set(board.legal_moves())
        for col in range(WIDTH):
            assert (scores[col] is not None) == (col in legal)


def test_negamax_consistency(solver):
    rng = random.Random(2)
    for _ in range(300):
        board = _random_nonterminal_board(rng)
        scores = solver.analyze(board)
        valid = [v for v in scores.values() if v is not None]

        assert solver.score(board) == max(valid)

        for col in board.legal_moves():
            child = board.play(col)
            if not child.is_terminal():
                assert scores[col] == -solver.score(child)
