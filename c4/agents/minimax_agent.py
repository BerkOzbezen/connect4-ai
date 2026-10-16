"""Negamax + alpha-beta agent with a hand-written evaluation function."""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from c4.agents.base import Agent
from c4.board import H1, HEIGHT, WIDTH, Board, COLUMN_MASK

# -- hand-written evaluation function ---------------------------------------
#
# eval(board) = sum over every 4-cell window ("line") of a per-window score
#   (+OPEN_TWO/+OPEN_THREE for the player to move's open windows, the
#    mirrored negative for the opponent's) + a per-column center bonus.
# A window only scores if it is "open", i.e. contains stones of at most one
# player (a window with both players' stones can never become 4-in-a-row).

OPEN_TWO = 2
OPEN_THREE = 8
CENTER_COL_WEIGHT = [1, 2, 3, 4, 3, 2, 1]
assert len(CENTER_COL_WEIGHT) == WIDTH

WIN_SCORE = 1_000_000

# Column exploration order, center-out (same convention as the Pons solver).
_COLUMN_ORDER = sorted(range(WIDTH), key=lambda c: -CENTER_COL_WEIGHT[c])


def _generate_windows() -> list[int]:
    windows = []
    # horizontal
    for row in range(HEIGHT):
        for col in range(WIDTH - 3):
            windows.append(sum(1 << ((col + k) * H1 + row) for k in range(4)))
    # vertical
    for col in range(WIDTH):
        for row in range(HEIGHT - 3):
            windows.append(sum(1 << (col * H1 + row + k) for k in range(4)))
    # diagonal "/" (up-right)
    for col in range(WIDTH - 3):
        for row in range(HEIGHT - 3):
            windows.append(sum(1 << ((col + k) * H1 + row + k) for k in range(4)))
    # diagonal "\" (down-right)
    for col in range(WIDTH - 3):
        for row in range(3, HEIGHT):
            windows.append(sum(1 << ((col + k) * H1 + row - k) for k in range(4)))
    return windows


_WINDOWS = _generate_windows()
assert len(_WINDOWS) == 69  # known total number of 4-in-a-row windows on 7x6


def evaluate(board: Board) -> int:
    """Heuristic score of ``board`` from the perspective of the player to move.

    Only meaningful for non-terminal positions -- callers must check
    ``board.is_terminal()`` themselves and use the exact terminal score.
    """
    me = board.position
    opp = board.mask ^ board.position

    score = 0
    for window in _WINDOWS:
        my_count = (me & window).bit_count()
        opp_count = (opp & window).bit_count()
        if my_count and opp_count:
            continue  # blocked window, cannot become 4-in-a-row for either side
        if opp_count == 0:
            if my_count == 2:
                score += OPEN_TWO
            elif my_count == 3:
                score += OPEN_THREE
        elif my_count == 0:
            if opp_count == 2:
                score -= OPEN_TWO
            elif opp_count == 3:
                score -= OPEN_THREE

    for col in range(WIDTH):
        my_in_col = (me & COLUMN_MASK[col]).bit_count()
        opp_in_col = (opp & COLUMN_MASK[col]).bit_count()
        score += CENTER_COL_WEIGHT[col] * (my_in_col - opp_in_col)

    return score


def _terminal_score(board: Board) -> int:
    """Exact score of a terminal position, scaled by moves played so that
    faster wins and slower losses are preferred over equally-terminal
    alternatives found at different depths."""
    result = board.result()
    if result == 0:
        return 0
    return -(WIN_SCORE - board.num_moves)  # result == -1: player to move has lost


class MinimaxAgent(Agent):
    name = "minimax"

    def __init__(self, depth: int, seed: Optional[int] = None, name: Optional[str] = None) -> None:
        self.depth = depth
        self.rng = random.Random(seed)
        self.last_move_time: Optional[float] = None
        # Distinct names matter: different depths must be distinguishable
        # agents in tournaments/Elo, not all collapse to "minimax".
        self.name = name or f"minimax{depth}"

    def _ordered_moves(self, board: Board) -> list[int]:
        legal = set(board.legal_moves())
        return [col for col in _COLUMN_ORDER if col in legal]

    def _negamax(self, board: Board, depth: int, alpha: float, beta: float) -> float:
        if board.is_terminal():
            return _terminal_score(board)
        if depth == 0:
            return evaluate(board)

        best = -math.inf
        for col in self._ordered_moves(board):
            child = board.play(col)
            score = -self._negamax(child, depth - 1, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break  # alpha-beta cutoff
        return best

    def move_scores(self, board: Board) -> dict[int, float]:
        # Deliberately a *full* (-inf, inf) window for every column, not a
        # narrowing root window shared across siblings: with a shared window,
        # a column that gets alpha-beta-cut returns only a bound (e.g. "at
        # most -24"), not its true value (which could be far worse, e.g.
        # -999990). Comparing such bounds against other columns' exact
        # values with `==`/`max` can then pick a move that only *looks*
        # tied for best. Every column here gets its exact minimax value, so
        # select_move's argmax over this dict is always correct.
        scores: dict[int, float] = {}
        for col in self._ordered_moves(board):
            child = board.play(col)
            scores[col] = -self._negamax(child, self.depth - 1, -math.inf, math.inf)
        return scores

    def select_move(self, board: Board) -> int:
        t0 = time.perf_counter()
        scores = self.move_scores(board)
        self.last_move_time = time.perf_counter() - t0

        best = max(scores.values())
        best_cols = [col for col, s in scores.items() if s == best]
        return self.rng.choice(best_cols)
