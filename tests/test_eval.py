"""Tests for c4.eval (metrics, tournament, elo)."""

from __future__ import annotations

from pathlib import Path

import pytest

from c4.agents.heuristic_agent import HeuristicAgent
from c4.agents.random_agent import RandomAgent
from c4.agents.solver_agent import SolverAgent
from c4.eval.elo import compute_elo
from c4.eval.metrics import evaluate_omr
from c4.eval.testset import load_testset
from c4.eval.tournament import GameResult, play_game, vs_solver, play_match
from c4.solver import Solver

SMOKE_TESTSET = Path("data/testset_smoke.jsonl")


@pytest.fixture(scope="module")
def smoke_testset():
    if not SMOKE_TESTSET.exists():
        pytest.skip(f"{SMOKE_TESTSET} not found; generate it first (see M3 session notes)")
    return load_testset(SMOKE_TESTSET)


def test_solver_agent_is_perfect_on_smoke_testset(smoke_testset):
    with Solver() as solver:
        agent = SolverAgent(solver, seed=0)
        result = evaluate_omr(agent, smoke_testset)
    assert result["omr_weak"] == 1.0
    assert result["omr_strong"] == 1.0


def test_random_agent_omr_weak_is_plausible(smoke_testset):
    agent = RandomAgent(seed=0)
    result = evaluate_omr(agent, smoke_testset)
    assert 0.0 < result["omr_weak"] < 1.0


def test_elo_recovers_correct_order_from_synthetic_results():
    # A always beats B, B always beats "random" -> A > B > random.
    results = (
        [GameResult("A", "B", "A", 1, 20, ()) for _ in range(20)]
        + [GameResult("B", "random", "B", 1, 20, ()) for _ in range(20)]
    )
    ratings = compute_elo(results, anchor="random")
    assert ratings["random"] == 0.0
    assert ratings["A"] > ratings["B"] > ratings["random"]


def test_solver_vs_itself_first_seat_always_wins():
    # From the empty board, perfect play: the first player always wins,
    # regardless of which of the solver's equally-optimal moves get picked.
    with Solver() as solver:
        a = SolverAgent(solver, seed=0, name="solver_a")
        b = SolverAgent(solver, seed=1, name="solver_b")
        for _ in range(5):
            r = play_game(a, b)
            assert r.winner_seat == 1
            r = play_game(b, a)
            assert r.winner_seat == 1


def test_no_agent_beats_or_draws_solver_as_second_player():
    with Solver() as solver:
        solver_agent = SolverAgent(solver, seed=0)
        for agent in (RandomAgent(seed=0), HeuristicAgent(seed=0)):
            stats = vs_solver(agent, solver_agent, n=10)
            assert stats["as_second"]["win"] == 0
            assert stats["as_second"]["draw"] == 0
            assert stats["as_second"]["loss"] == 10


def test_tournament_swaps_colors():
    a = HeuristicAgent(seed=1, name="heuristic_a")
    b = HeuristicAgent(seed=2, name="heuristic_b")
    results = play_match(a, b, n_games=4, seed=0)
    first_players = [r.first_player for r in results]
    assert first_players.count(a.name) == 2
    assert first_players.count(b.name) == 2
