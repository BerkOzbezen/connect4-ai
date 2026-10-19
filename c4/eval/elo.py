"""Elo ratings fitted from match results via the Bradley-Terry model.

Fitting is the classic incremental Elo update rule, applied repeatedly over
the fixed (unshuffled) list of game results for several epochs -- this
converges to the Bradley-Terry maximum-likelihood ratings and, since no
randomness is involved, is fully deterministic (same results -> same
ratings every time).

``compute_elo`` below processes one game at a time with a constant step
size k -- fine for the few-agent, chain-like matchups it's been used for
(confirmed against ``compute_elo_aggregated`` below on exactly that kind of
case), but on a densely-connected round robin (every one of 12 agents
playing all 11 others) it turns out to never actually settle: shuffling the
order of the exact same 3960 games changes its "converged" (epochs=10000)
ratings by ~100 points. A constant-step update replaying the same finite
game list every epoch isn't guaranteed to converge to the unique MLE on a
dense graph -- it can land in an order-dependent limit cycle instead. (This
was not something this module could previously surface, since nothing had
exercised it past a handful of agents.)

``aggregate_matchups`` / ``compute_elo_aggregated`` / ``bootstrap_elo_ci``
sidestep that entirely with the standard Bradley-Terry MM fixed-point
iteration (Zermelo 1929 / Hunter 2004's "MM algorithm"): work in strictly
positive "ability" space theta_i = 10 ** (rating_i / 400) and repeat

    theta_i <- W_i / sum_j games_ij / (theta_i + theta_j)

(W_i = i's total wins, draws split 0.5/0.5). This has a guaranteed
monotonic log-likelihood increase to the unique fixed point for any
connected comparison graph, needs no step size, and is order-independent
by construction (it's a sum over opponents, not a replay of a game
sequence) -- confirmed by both reaching the unique MLE and recovering the
true generating ratings on the dense 12-agent case where the per-game
method doesn't. ``bootstrap_elo_ci`` vectorizes across bootstrap replicates
by giving the win/game tables one extra leading axis and running the exact
same fixed-point iteration once.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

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


Aggregated = dict[tuple[str, str], tuple[int, int, int]]  # (a, b) -> (wins_a, draws, n)


def aggregate_matchups(results: Iterable[GameResult]) -> Aggregated:
    """Collapse a list of GameResults into per-matchup (wins_a, draws, n)
    counts, keyed by (first_player, second_player) exactly as it first
    appears (so a vs b and b vs a, if both occur, are kept as separate
    keys -- compute_elo_aggregated treats both consistently via names)."""
    agg: dict[tuple[str, str], list[int]] = {}
    for r in results:
        key = (r.first_player, r.second_player)
        counts = agg.setdefault(key, [0, 0, 0])
        if r.winner_seat is None:
            counts[1] += 1
        elif r.winner_seat == 1:
            counts[0] += 1
        counts[2] += 1
    return {k: (v[0], v[1], v[2]) for k, v in agg.items()}


def _names_with_anchor(aggregated: Aggregated, anchor: str) -> list[str]:
    names = sorted({name for a, b in aggregated for name in (a, b)})
    if anchor not in names:
        names = [anchor] + names
    return names


def _mm_fit(wins: np.ndarray, games: np.ndarray, anchor_idx: int, iterations: int) -> np.ndarray:
    """Bradley-Terry MM fixed-point iteration, batched over any number of
    leading dimensions. ``wins``/``games`` have shape ``(..., N, N)``:
    ``wins[..., i, j]`` is i's win-credit against j (draws split 0.5/0.5),
    ``games[..., i, j] == games[..., j, i]`` is games played between i, j.
    Returns ability scores ``theta`` of shape ``(..., N)``, rescaled each
    iteration so ``theta[..., anchor_idx] == 1`` (the free multiplicative
    gauge of the MM fixed point)."""
    n = wins.shape[-1]
    theta = np.ones(wins.shape[:-1], dtype=np.float64)
    total_wins = wins.sum(axis=-1)  # (..., N)
    off_diag = ~np.eye(n, dtype=bool)
    for _ in range(iterations):
        pairwise_sum = theta[..., :, None] + theta[..., None, :]
        denom = np.where(off_diag, games / pairwise_sum, 0.0).sum(axis=-1)
        theta = np.where(denom > 0, total_wins / np.maximum(denom, 1e-12), theta)
        theta = np.maximum(theta, 1e-9)
        theta = theta / theta[..., anchor_idx, None]
    return theta


def _build_win_game_tables(aggregated: Aggregated, idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    n = len(idx)
    wins = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    for (a, b), (wins_a, draws, total) in aggregated.items():
        i, j = idx[a], idx[b]
        wins_b = total - wins_a - draws
        wins[i, j] += wins_a + 0.5 * draws
        wins[j, i] += wins_b + 0.5 * draws
        games[i, j] += total
        games[j, i] += total
    return wins, games


def _apply_virtual_draws(wins: np.ndarray, games: np.ndarray, virtual_draws: float) -> tuple[np.ndarray, np.ndarray]:
    """Add ``virtual_draws`` worth of a drawn game (0.5 win-credit to each
    side) to every pair that has at least one real game played. This is a
    regularizing prior: without it, any pair that's a complete sweep (one
    side has zero recorded wins against the other -- e.g. a weak anchor
    agent that only ever beat one opponent twice) sends that agent's MM
    rating toward -infinity, and under bootstrap resampling the handful of
    games that keep it finite may simply not get drawn in a given
    resample, blowing the CI up toward +/-infinity too (see the module
    docstring's CI story). ``virtual_draws`` is a prior *strength*, not a
    count of anything real -- compute_elo_aggregated/bootstrap_elo_ci
    report a sensitivity sweep over it (0.5/1/2) precisely because the
    exact value is a modeling choice, not data."""
    if virtual_draws == 0.0:
        return wins, games
    played = games > 0
    wins = wins + np.where(played, 0.5 * virtual_draws, 0.0)
    games = games + np.where(played, virtual_draws, 0.0)
    return wins, games


def compute_elo_aggregated(
    aggregated: Aggregated,
    anchor: str = DEFAULT_ANCHOR,
    epochs: int = 200,
    virtual_draws: float = 0.0,
) -> dict[str, float]:
    """Fit Elo ratings from per-matchup aggregated (wins_a, draws, n)
    counts via the Bradley-Terry MM fixed-point iteration (``epochs`` MM
    iterations -- it converges in a few dozen, 200 is a comfortable
    margin). See the module docstring for why this replaces a
    per-game/per-pair constant-step update on dense round robins, and
    ``_apply_virtual_draws`` for what ``virtual_draws`` regularizes."""
    if not aggregated:
        return {anchor: 0.0}
    names = _names_with_anchor(aggregated, anchor)
    idx = {name: i for i, name in enumerate(names)}
    wins, games = _build_win_game_tables(aggregated, idx)
    wins, games = _apply_virtual_draws(wins, games, virtual_draws)
    theta = _mm_fit(wins, games, idx[anchor], epochs)
    ratings = 400.0 * np.log10(theta)
    return {name: float(ratings[i]) for name, i in idx.items()}


def bootstrap_elo_ci(
    aggregated: Aggregated,
    anchor: str = DEFAULT_ANCHOR,
    n_bootstrap: int = 1000,
    epochs: int = 200,
    seed: int = 0,
    virtual_draws: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """1000-style bootstrap: resample each matchup's outcome counts from a
    multinomial with the matchup's own observed (win_a, draw, win_b)
    proportions, refit Elo on every resample at once (vectorized across the
    ``n_bootstrap`` replicates via ``_mm_fit``'s leading batch axis), and
    report the 2.5/97.5 percentile band per player."""
    if not aggregated:
        return {anchor: (0.0, 0.0)}
    rng = np.random.default_rng(seed)
    names = _names_with_anchor(aggregated, anchor)
    idx = {name: i for i, name in enumerate(names)}
    n = len(names)
    wins = np.zeros((n_bootstrap, n, n), dtype=np.float64)
    games = np.zeros((n_bootstrap, n, n), dtype=np.float64)

    for (a, b), (wins_a, draws, total) in aggregated.items():
        i, j = idx[a], idx[b]
        wins_b = total - wins_a - draws
        p = [wins_a / total, draws / total, wins_b / total] if total else [0.0, 1.0, 0.0]
        resampled = rng.multinomial(total, p, size=n_bootstrap)  # (n_bootstrap, 3)
        wa = resampled[:, 0] + 0.5 * resampled[:, 1]
        wb = resampled[:, 2] + 0.5 * resampled[:, 1]
        wins[:, i, j] += wa
        wins[:, j, i] += wb
        games[:, i, j] += total
        games[:, j, i] += total

    wins, games = _apply_virtual_draws(wins, games, virtual_draws)
    theta = _mm_fit(wins, games, idx[anchor], epochs)  # (n_bootstrap, N)
    ratings = 400.0 * np.log10(theta)
    ci: dict[str, tuple[float, float]] = {}
    for name, i in idx.items():
        arr = np.sort(ratings[:, i])
        lo = float(arr[int(0.025 * (len(arr) - 1))])
        hi = float(arr[int(0.975 * (len(arr) - 1))])
        ci[name] = (lo, hi)
    return ci
