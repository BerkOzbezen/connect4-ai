"""Tests for c4.board.Board.

The most important test here is the cross-validation against a small,
independent, numpy-array-based reference engine: thousands of random
games are played on both engines in parallel and every legal move's
win/draw outcome is compared.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from c4.board import HEIGHT, WIDTH, Board

# ---------------------------------------------------------------------------
# A deliberately simple, independent reference engine used only in tests.
# ---------------------------------------------------------------------------


class _RefBoard:
    """Plain numpy-array Connect Four engine, used to cross-check Board."""

    DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]

    def __init__(self) -> None:
        self.grid = np.zeros((HEIGHT, WIDTH), dtype=np.int8)  # 0 empty, 1/2 player
        self.heights = [0] * WIDTH
        self.current_player = 1
        self.num_moves = 0

    def legal_moves(self) -> list[int]:
        return [c for c in range(WIDTH) if self.heights[c] < HEIGHT]

    def _has_line_through(self, row: int, col: int, player: int) -> bool:
        for dr, dc in self.DIRECTIONS:
            count = 1
            r, c = row + dr, col + dc
            while 0 <= r < HEIGHT and 0 <= c < WIDTH and self.grid[r, c] == player:
                count += 1
                r += dr
                c += dc
            r, c = row - dr, col - dc
            while 0 <= r < HEIGHT and 0 <= c < WIDTH and self.grid[r, c] == player:
                count += 1
                r -= dr
                c -= dc
            if count >= 4:
                return True
        return False

    def would_win(self, col: int) -> bool:
        """Would playing ``col`` right now win for the player to move?"""
        row = self.heights[col]
        player = self.current_player
        self.grid[row, col] = player
        won = self._has_line_through(row, col, player)
        self.grid[row, col] = 0
        return won

    def play(self, col: int) -> None:
        row = self.heights[col]
        self.grid[row, col] = self.current_player
        self.heights[col] += 1
        self.num_moves += 1
        self.current_player = 3 - self.current_player

    def is_full(self) -> bool:
        return self.num_moves == WIDTH * HEIGHT


# ---------------------------------------------------------------------------
# Directed tests for each winning direction.
# ---------------------------------------------------------------------------


def test_horizontal_win():
    board = Board.from_moves([0, 6, 1, 6, 2, 6])
    assert board.is_winning_move(3)
    board = board.play(3)
    assert board.is_terminal()
    assert board.result() == -1  # O to move, X just won


def test_vertical_win():
    board = Board.from_moves([0, 6, 0, 6, 0, 6])
    assert board.is_winning_move(0)
    board = board.play(0)
    assert board.is_terminal()
    assert board.result() == -1


def test_diagonal_up_win():
    """'/' diagonal: (0,0), (1,1), (2,2), (3,3)."""
    board = Board.from_moves([0, 1, 1, 2, 3, 2, 2, 3, 3, 4])
    assert board.is_winning_move(3)
    board = board.play(3)
    assert board.is_terminal()
    assert board.result() == -1


def test_diagonal_down_win():
    """'\\' diagonal: (3,0), (2,1), (1,2), (0,3)."""
    board = Board.from_moves([3, 2, 2, 1, 0, 1, 1, 0, 0, 4])
    assert board.is_winning_move(0)
    board = board.play(0)
    assert board.is_terminal()
    assert board.result() == -1


def test_is_winning_move_for_opponent():
    # After X plays [0,6,1,6,2,6], O is to move and must block column 3
    # (X would win there) -- i.e. it's a winning move *for the opponent*
    # (X), not for O (the player to move).
    board = Board.from_moves([0, 6, 1, 6, 2, 6])
    assert board.current_player == 1  # X to move, about to win
    board = board.play(3)
    assert board.current_player == 2  # O to move now; too late, X already won
    # Build the pre-win position again to test the *before* state instead.
    pre = Board.from_moves([0, 6, 1, 6, 2])
    assert pre.current_player == 2  # O to move
    assert not pre.is_winning_move(3)  # O doesn't win by playing col 3
    assert pre.is_winning_move_for_opponent(3)  # but X would, if O passes


def test_result_perspective():
    # After a win, result() is reported from the perspective of the player
    # who is now to move, i.e. the *loser*: it must be -1, never +1.
    board = Board.from_moves([0, 6, 1, 6, 2, 6, 3])
    assert board.current_player == 2  # O is to move
    assert board.result() == -1


# ---------------------------------------------------------------------------
# API / structural tests.
# ---------------------------------------------------------------------------


def test_play_full_column_raises():
    board = Board.empty()
    for _ in range(HEIGHT):
        board = board.play(0)
    assert not board.can_play(0)
    with pytest.raises(ValueError):
        board.play(0)


def test_from_moves_string_and_list_agree():
    a = Board.from_moves("3342")
    b = Board.from_moves([3, 3, 4, 2])
    assert a.position == b.position
    assert a.mask == b.mask
    assert a.moves == (3, 3, 4, 2)


def test_moves_roundtrip():
    seq = [3, 2, 4, 1, 5, 0, 6, 3, 2]
    board = Board.from_moves(seq)
    assert board.moves == tuple(seq)
    assert Board.from_moves(board.moves).position == board.position
    assert Board.from_moves(board.moves).mask == board.mask


def test_mirror_twice_is_identity():
    board = Board.from_moves([0, 6, 1, 5, 2, 4, 3])
    mirrored_twice = board.mirror().mirror()
    assert mirrored_twice.position == board.position
    assert mirrored_twice.mask == board.mask
    assert mirrored_twice.moves == board.moves


def test_full_board_draw():
    # A known 42-move sequence (found by random search, verified to contain
    # no four-in-a-row for either player) that fills the board exactly.
    moves = [5, 0, 2, 3, 0, 2, 6, 0, 3, 5, 4, 6, 5, 0, 6, 6, 4, 3, 3, 6, 1,
              0, 0, 2, 2, 4, 5, 4, 1, 3, 4, 3, 4, 6, 5, 5, 2, 2, 1, 1, 1, 1]
    assert len(moves) == WIDTH * HEIGHT
    board = Board.from_moves(moves)
    assert board.num_moves == WIDTH * HEIGHT
    assert not board.legal_moves()
    assert board.is_terminal()
    assert board.result() == 0


def test_mirror_flips_columns():
    board = Board.from_moves([0, 0, 1])
    mirrored = board.mirror()
    assert mirrored.moves == (6, 6, 5)
    assert mirrored.legal_moves() == sorted(WIDTH - 1 - c for c in board.legal_moves())


# ---------------------------------------------------------------------------
# Cross-validation against the reference engine over many random games.
# ---------------------------------------------------------------------------


def test_cross_validation_random_games():
    rng = random.Random(42)
    n_games = 10_000
    found_draw = False

    for _ in range(n_games):
        board = Board.empty()
        ref = _RefBoard()

        while True:
            legal = board.legal_moves()
            assert legal == ref.legal_moves()

            if not legal:
                # Board full: both engines must agree it's a draw.
                assert board.is_terminal()
                assert board.result() == 0
                assert ref.is_full()
                found_draw = True
                break

            for col in legal:
                assert board.is_winning_move(col) == ref.would_win(col)

            col = rng.choice(legal)
            win_now = board.is_winning_move(col)

            board = board.play(col)
            ref.play(col)

            if win_now:
                assert board.is_terminal()
                assert board.result() == -1
                break

            if ref.is_full():
                assert board.is_terminal()
                assert board.result() == 0
                found_draw = True
                break

    assert found_draw, "expected at least one drawn (fully filled) game among random games"
