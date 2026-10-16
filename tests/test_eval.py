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
from c4.eval.tournament import GameResult, play_match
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
        [GameResult("A", "B", "A", 20, ()) for _ in range(20)]
        + [GameResult("B", "random", "B", 20, ()) for _ in range(20)]
    )
    ratings = compute_elo(results, anchor="random")
    assert ratings["random"] == 0.0
    assert ratings["A"] > ratings["B"] > ratings["random"]


def test_tournament_swaps_colors():
    a = HeuristicAgent(seed=1, name="heuristic_a")
    b = HeuristicAgent(seed=2, name="heuristic_b")
    results = play_match(a, b, n_games=4, seed=0)
    first_players = [r.first_player for r in results]
    assert first_players.count(a.name) == 2
    assert first_players.count(b.name) == 2
