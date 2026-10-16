"""Optimal-move-rate (OMR) evaluation against a solver-labeled test set.

Two notions of "optimal" are reported (see CLAUDE.md):
  - OMR-weak (main metric): the chosen move preserves the position's
    theoretical result, i.e. sign(scores[move]) == sign(max(scores)).
  - OMR-strong: the chosen move is one of the actual best (max-score) moves.

Each has its own "trivial" definition (a position where every legal move is
equally optimal under that definition), and OMR is additionally reported
restricted to non-trivial positions.
"""

from __future__ import annotations

import time
from typing import Optional

from c4.agents.base import Agent
from c4.board import Board

PHASES = ("opening", "midgame", "endgame")


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def evaluate_omr(agent: Agent, testset: list[dict]) -> dict:
    """Evaluate ``agent`` against a solver-labeled ``testset`` (as produced
    by ``c4.eval.testset.generate_testset`` / ``load_testset``)."""
    n = len(testset)
    weak_hits = strong_hits = 0
    weak_hits_nt = strong_hits_nt = 0
    n_nt_weak = n_nt_strong = 0
    by_phase = {p: {"weak": 0, "strong": 0, "n": 0} for p in PHASES}
    errors = {"win_to_draw": 0, "win_to_loss": 0, "draw_to_loss": 0}
    total_time = 0.0

    for rec in testset:
        board = Board.from_moves(rec["moves"])
        scores: list[Optional[int]] = rec["scores"]
        legal_scores = [s for s in scores if s is not None]
        max_score = max(legal_scores)
        true_sign = _sign(max_score)
        trivial_strong = rec["n_best"] == rec["n_legal"]
        trivial_weak = all(_sign(s) == true_sign for s in legal_scores)

        t0 = time.perf_counter()
        move = agent.select_move(board)
        total_time += time.perf_counter() - t0

        chosen_score = scores[move]
        chosen_sign = _sign(chosen_score)
        weak_ok = chosen_sign == true_sign
        strong_ok = chosen_score == max_score

        weak_hits += int(weak_ok)
        strong_hits += int(strong_ok)
        if not trivial_weak:
            n_nt_weak += 1
            weak_hits_nt += int(weak_ok)
        if not trivial_strong:
            n_nt_strong += 1
            strong_hits_nt += int(strong_ok)

        phase = rec["phase"]
        by_phase[phase]["n"] += 1
        by_phase[phase]["weak"] += int(weak_ok)
        by_phase[phase]["strong"] += int(strong_ok)

        if true_sign == 1 and chosen_sign == 0:
            errors["win_to_draw"] += 1
        elif true_sign == 1 and chosen_sign == -1:
            errors["win_to_loss"] += 1
        elif true_sign == 0 and chosen_sign == -1:
            errors["draw_to_loss"] += 1

    def _rate(hits: int, total: int) -> Optional[float]:
        return hits / total if total else None

    return {
        "n": n,
        "omr_weak": _rate(weak_hits, n),
        "omr_strong": _rate(strong_hits, n),
        "omr_weak_nontrivial": _rate(weak_hits_nt, n_nt_weak),
        "omr_strong_nontrivial": _rate(strong_hits_nt, n_nt_strong),
        "n_nontrivial_weak": n_nt_weak,
        "n_nontrivial_strong": n_nt_strong,
        "by_phase": {
            p: {
                "omr_weak": _rate(by_phase[p]["weak"], by_phase[p]["n"]),
                "omr_strong": _rate(by_phase[p]["strong"], by_phase[p]["n"]),
                "n": by_phase[p]["n"],
            }
            for p in PHASES
        },
        "errors": errors,
        "avg_move_time": total_time / n if n else None,
    }
