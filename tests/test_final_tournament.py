"""Unit tests for scripts/exp_final_tournament.py's resumability and
timing-based decision-rule helpers (the parts that aren't exercised by the
--smoke integration test in tests/test_m6_smoke.py, which uses toy agents
too fast to ever trigger the decision rule)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.base import Agent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.tournament import play_game  # noqa: E402
from scripts.exp_final_tournament import (  # noqa: E402
    apply_tournament_decision_rule,
    append_matches,
    estimate_tournament_seconds,
    load_completed_matchups,
    load_completed_vs_solver,
    measure_ms_per_move,
    run_round_robin,
)


class _SlowAgent(Agent):
    """select_move burns a fixed amount of wall-clock time, so the timing
    probe and decision rule can be tested deterministically."""

    def __init__(self, ms: float, name: str) -> None:
        self.ms = ms
        self.name = name

    def select_move(self, board: Board) -> int:
        time.sleep(self.ms / 1000.0)
        return board.legal_moves()[0]


def test_measure_ms_per_move_is_in_the_right_ballpark():
    agent = _SlowAgent(ms=5.0, name="slow")
    measured = measure_ms_per_move(agent, n_samples=5, seed=0)
    assert 4.0 < measured < 20.0  # loose bound, OS scheduling jitter


def test_estimate_tournament_seconds_scales_with_openings_and_speed():
    ms = {"a": 10.0, "b": 10.0}
    short = estimate_tournament_seconds(ms, n_openings=10)
    long = estimate_tournament_seconds(ms, n_openings=20)
    assert long == 2 * short
    assert short > 0


def test_decision_rule_shrinks_openings_then_drops_az_s200():
    # 11 fast agents + a very slow az_s200: the round-robin's estimated
    # duration (dominated by az_s200's 11 pairs) exceeds 4h both before
    # and after the 30->20 openings cut, so both decision steps fire.
    # n_samples=3 (instead of the default 15) keeps the timing probe itself
    # fast even with az_s200's deliberately large per-move delay.
    agents = {f"fast{i}": _SlowAgent(ms=5.0, name=f"fast{i}") for i in range(11)}
    agents["az_s200"] = _SlowAgent(ms=3000.0, name="az_s200")
    log: list[str] = []
    tournament_agents, n_openings = apply_tournament_decision_rule(
        agents, n_openings=30, seed=0, log_lines=log, n_samples=3
    )
    assert n_openings == 20
    assert "az_s200" not in tournament_agents
    assert any("KARAR" in line for line in log)


def test_decision_rule_leaves_fast_agents_untouched():
    agents = {name: _SlowAgent(ms=0.1, name=name) for name in ("random", "heuristic", "minimax2")}
    log: list[str] = []
    tournament_agents, n_openings = apply_tournament_decision_rule(agents, n_openings=30, seed=0, log_lines=log)
    assert n_openings == 30
    assert set(tournament_agents) == set(agents)
    assert not any("KARAR" in line for line in log)


def test_append_and_load_completed_matchups_round_trip(tmp_path):
    matches_csv = tmp_path / "matches.csv"
    a, b = RandomAgent(seed=0, name="a"), RandomAgent(seed=1, name="b")
    results = [play_game(a, b), play_game(b, a)]
    append_matches(matches_csv, results)

    loaded = load_completed_matchups(matches_csv, {"a", "b"})
    key = frozenset(("a", "b"))
    assert len(loaded[key]) == 2
    assert {r.first_player for r in loaded[key]} == {"a", "b"}


def test_run_round_robin_resume_skips_completed_matchups(tmp_path):
    matches_csv = tmp_path / "matches.csv"
    agents = {name: RandomAgent(seed=i, name=name) for i, name in enumerate(("a", "b", "c"))}
    openings = [[3, 3], [2, 4]]

    first = run_round_robin(agents, openings, matches_csv, resume=True)
    assert len(first) == 3 * 2 * len(openings)  # 3 pairs x 2 colors x 2 openings

    # Running again with resume=True should skip every matchup (no new
    # rows appended) and return the exact same games read back from disk.
    second = run_round_robin(agents, openings, matches_csv, resume=True)
    assert len(second) == len(first)
    with matches_csv.open(encoding="utf-8") as f:
        assert sum(1 for _ in f) - 1 == len(first)  # header + rows, no duplicates


def test_load_completed_vs_solver_round_trip(tmp_path):
    import csv

    path = tmp_path / "vs_solver.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "win", "draw", "loss"])
        writer.writeheader()
        writer.writerow({"agent": "heuristic", "win": 10, "draw": 2, "loss": 3})

    loaded = load_completed_vs_solver(path, {"heuristic", "random"})
    assert loaded == {"heuristic": {"win": 10, "draw": 2, "loss": 3}}
