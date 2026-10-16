"""Tests for the baseline agents (c4.agents)."""

from __future__ import annotations

from c4.agents.heuristic_agent import HeuristicAgent
from c4.agents.minimax_agent import MinimaxAgent
from c4.board import Board

# X about to win at column 3 (row 0: cols 0,1,2 already X).
_WINNING_BOARD = Board.from_moves([0, 6, 1, 6, 2, 6])
# O to move, must block column 3 or X wins next.
_BLOCK_BOARD = Board.from_moves([0, 6, 1, 6, 2])


def test_heuristic_finds_immediate_win():
    agent = HeuristicAgent(seed=0)
    assert agent.select_move(_WINNING_BOARD) == 3


def test_heuristic_blocks_single_threat():
    agent = HeuristicAgent(seed=0)
    assert agent.select_move(_BLOCK_BOARD) == 3


def test_minimax_finds_immediate_win():
    for depth in (2, 4):
        agent = MinimaxAgent(depth=depth, seed=0)
        assert agent.select_move(_WINNING_BOARD) == 3


def test_minimax_blocks_single_threat():
    for depth in (2, 4):
        agent = MinimaxAgent(depth=depth, seed=0)
        assert agent.select_move(_BLOCK_BOARD) == 3


def test_minimax_move_scores_perspective():
    agent = MinimaxAgent(depth=4, seed=0)
    scores = agent.move_scores(_WINNING_BOARD)
    assert scores[3] == max(scores.values())
    assert scores[3] > 0


def test_minimax_move_scores_are_exact_not_bounds():
    # Regression test: move_scores() must give every column its true
    # minimax value, not a root-alpha-beta *bound*. A shared narrowing
    # window across sibling root moves can cut a losing column off early
    # with a bound that happens to numerically tie a genuinely-better
    # column's exact value (e.g. both read -24), even though the cut-off
    # column is actually a forced loss (true value -999990). Picking among
    # such "ties" then sometimes selects the actually-losing move.
    board = Board.from_moves([1, 3, 6, 4, 0, 3, 4, 2])
    agent = MinimaxAgent(depth=6, seed=0)
    scores = agent.move_scores(board)
    assert scores[5] > -1000  # column 5 is not a forced loss
    assert scores[0] < -900000  # columns 0 and 6 *are* forced losses
    assert scores[6] < -900000
    assert agent.select_move(board) == 5


def test_minimax_agents_have_distinct_names():
    a2 = MinimaxAgent(depth=2)
    a4 = MinimaxAgent(depth=4)
    assert a2.name != a4.name
