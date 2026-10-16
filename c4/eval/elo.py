"""Elo ratings fitted from match results via the Bradley-Terry model.

Fitting is the classic incremental Elo update rule, applied repeatedly over
the fixed (unshuffled) list of game results for several epochs -- this
converges to the Bradley-Terry maximum-likelihood ratings and, since no
randomness is involved, is fully deterministic (same results -> same
ratings every time).
"""

from __future__ import annotations

from typing import Iterable

from c4.eval.tournament import GameResult

DEFAULT_ANCHOR = "random"


def compute_elo(
    results: Iterable[GameResult],
    anchor: str = DEFAULT_ANCHOR,
    epochs: int = 500,
    k: float = 16.0,
) -> dict[str, float]:
    """Fit Elo ratings from ``results``, with ``anchor``'s rating fixed at 0."""
    games: list[tuple[str, str, float]] = []  # (name_a, name_b, score_a in {0, 0.5, 1})
    ratings: dict[str, float] = {anchor: 0.0}

    for r in results:
        a, b = r.first_player, r.second_player
        ratings.setdefault(a, 0.0)
        ratings.setdefault(b, 0.0)
        # Read the outcome off winner_seat (1/2/None), not by comparing the
        # `winner` name to `a` -- that comparison is unsound whenever a and
        # b happen to be the same name (e.g. an agent playing itself).
        if r.winner_seat is None:
            score_a = 0.5
        elif r.winner_seat == 1:
            score_a = 1.0
        else:
            score_a = 0.0
        games.append((a, b, score_a))

    if not games:
        return ratings

    for _ in range(epochs):
        for a, b, score_a in games:
            ra, rb = ratings[a], ratings[b]
            p_a = 1.0 / (1.0 + 10 ** (-(ra - rb) / 400.0))
            delta = k * (score_a - p_a)
            if a != anchor:
                ratings[a] += delta
            if b != anchor:
                ratings[b] -= delta

    return ratings
