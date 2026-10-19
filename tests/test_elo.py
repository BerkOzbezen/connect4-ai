"""Tests for c4.eval.elo's aggregated MM-based fit and bootstrap CI.

See the module docstring in c4/eval/elo.py for the full story: the old
per-game ``compute_elo`` (constant step size k=16) turns out not to
reliably converge to the Bradley-Terry MLE at all -- not just on large
dense round robins, but even on a trivial 3-player chain, where its
"converged" (epochs=100000) rating differs from the true MLE by ~30%. It
only approaches the true MLE once k is shrunk enough to behave like real
gradient descent (confirmed below with k=0.05). So the right correctness
checks for the new MM-based fit are: it agrees with a *properly converged*
small-step per-game fit, it's exactly order-independent, and it recovers
known ground-truth ratings on a dense round robin -- not "equals
compute_elo's default-k output", which isn't itself trustworthy on
anything but a handful of games.
"""

from __future__ import annotations

import itertools
import random
import time

import numpy as np

from c4.eval.elo import aggregate_matchups, bootstrap_elo_ci, compute_elo, compute_elo_aggregated
from c4.eval.tournament import GameResult


def _synthetic_results(seed: int = 0) -> tuple[list[GameResult], dict[str, float]]:
    """12 players with known true ratings, 66 matchups, 60 games each,
    outcomes drawn from the Bradley-Terry model those ratings imply."""
    rng = random.Random(seed)
    names = [f"p{i}" for i in range(12)]
    true_rating = {name: rng.uniform(-400, 400) for name in names}
    true_rating["p0"] = 0.0  # anchor

    results = []
    for a, b in itertools.combinations(names, 2):
        p_a = 1.0 / (1.0 + 10 ** (-(true_rating[a] - true_rating[b]) / 400.0))
        for _ in range(60):
            u = rng.random()
            draw_band = 0.08
            if u < draw_band:
                winner_seat = None
            elif u < draw_band + (1 - draw_band) * p_a:
                winner_seat = 1
            else:
                winner_seat = 2
            winner = None if winner_seat is None else (a if winner_seat == 1 else b)
            results.append(GameResult(a, b, winner, winner_seat, 20, ()))
    return results, true_rating


def test_aggregated_mm_fit_agrees_with_a_properly_converged_per_game_fit():
    # Non-separable (each edge has some losses too, so a finite MLE exists).
    results = (
        [GameResult("A", "B", "A", 1, 20, ()) for _ in range(15)]
        + [GameResult("A", "B", "B", 2, 20, ()) for _ in range(5)]
        + [GameResult("B", "random", "B", 1, 20, ()) for _ in range(15)]
        + [GameResult("B", "random", "random", 2, 20, ()) for _ in range(5)]
    )
    aggregated = aggregate_matchups(results)
    mm = compute_elo_aggregated(aggregated, anchor="random", epochs=200)
    # k=16 (the old default) doesn't converge here either -- shrink k so the
    # per-game update actually behaves like gradient descent on the MLE.
    converged_per_game = compute_elo(results, anchor="random", epochs=20000, k=0.05)
    for name in mm:
        assert abs(mm[name] - converged_per_game[name]) < 5.0, (
            f"{name}: mm={mm[name]:.2f} vs converged per-game={converged_per_game[name]:.2f}"
        )


def test_aggregated_mm_fit_is_order_independent():
    results, _ = _synthetic_results(seed=0)
    aggregated = aggregate_matchups(results)
    shuffled = dict(random.Random(7).sample(list(aggregated.items()), len(aggregated)))

    a = compute_elo_aggregated(aggregated, anchor="p0", epochs=200)
    b = compute_elo_aggregated(shuffled, anchor="p0", epochs=200)
    for name in a:
        assert abs(a[name] - b[name]) < 1e-6


def test_aggregated_mm_fit_recovers_true_ratings_on_dense_round_robin():
    results, true_rating = _synthetic_results(seed=0)
    aggregated = aggregate_matchups(results)
    fitted = compute_elo_aggregated(aggregated, anchor="p0", epochs=200)

    names = list(fitted.keys())
    est = np.array([fitted[n] for n in names])
    truth = np.array([true_rating[n] for n in names])
    assert np.corrcoef(est, truth)[0, 1] > 0.95


def test_bootstrap_elo_ci_is_fast_and_brackets_point_estimate():
    results, _ = _synthetic_results(seed=1)
    aggregated = aggregate_matchups(results)
    point = compute_elo_aggregated(aggregated, anchor="p0", epochs=200)

    t0 = time.perf_counter()
    ci = bootstrap_elo_ci(aggregated, anchor="p0", n_bootstrap=1000, epochs=200, seed=0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0, f"1000-resample bootstrap took {elapsed:.1f}s, expected < 60s"

    for name, rating in point.items():
        if name == "p0":
            continue
        lo, hi = ci[name]
        assert lo - 1e-6 <= rating <= hi + 1e-6, f"{name}: point={rating:.1f} outside CI [{lo:.1f}, {hi:.1f}]"


def _near_sweep_results() -> list[GameResult]:
    """Reproduces the M6 final-tournament failure mode: "random" has only
    2 real wins total (both against "heuristic"), zero against everyone
    else, with every other agent otherwise beating every other agent a
    healthy mix of the time. Bootstrap resamples that happen not to draw
    those 2 games make "random" a complete sweep victim against
    "heuristic" too, which (without a prior) sends the MM fit to
    +/-infinity depending on the resample."""
    names = ["random", "heuristic", "minimax2", "minimax6"]
    results = []
    # random vs heuristic: 2 wins for random, rest for heuristic (38 games)
    results += [GameResult("random", "heuristic", "random", 1, 20, ()) for _ in range(2)]
    results += [GameResult("random", "heuristic", "heuristic", 2, 20, ()) for _ in range(38)]
    # random vs everyone else: a total sweep (0 wins for random)
    for other in ("minimax2", "minimax6"):
        results += [GameResult("random", other, other, 2, 20, ()) for _ in range(40)]
    # everyone else: a healthy, non-degenerate mix
    for a, b in itertools.combinations(("heuristic", "minimax2", "minimax6"), 2):
        results += [GameResult(a, b, a, 1, 20, ()) for _ in range(25)]
        results += [GameResult(a, b, b, 2, 20, ()) for _ in range(15)]
    return results


def test_virtual_draws_prior_tames_near_sweep_ci_blowup():
    results = _near_sweep_results()
    aggregated = aggregate_matchups(results)

    ci_unregularized = bootstrap_elo_ci(aggregated, anchor="random", n_bootstrap=300, epochs=200, seed=0)
    # Without a prior, some resample drops both of random's 2 real wins,
    # making it a total sweep victim and blowing the upper CI bound up.
    assert ci_unregularized["heuristic"][1] > 5000.0

    ci_regularized = bootstrap_elo_ci(
        aggregated, anchor="random", n_bootstrap=300, epochs=200, seed=0, virtual_draws=1.0
    )
    for name, (lo, hi) in ci_regularized.items():
        assert hi < 2000.0, f"{name}: CI upper bound {hi:.1f} still blown up with virtual_draws=1"
        assert lo > -2000.0, f"{name}: CI lower bound {lo:.1f} still blown up with virtual_draws=1"


def test_virtual_draws_prior_sensitivity_is_small_for_well_behaved_data():
    # On non-degenerate data, the exact prior strength shouldn't matter
    # much -- a sensitivity sweep is a sanity check, not expected to flip
    # rankings.
    results, _ = _synthetic_results(seed=0)
    aggregated = aggregate_matchups(results)
    fits = {
        p: compute_elo_aggregated(aggregated, anchor="p0", epochs=200, virtual_draws=p) for p in (0.0, 0.5, 1.0, 2.0)
    }
    ranking_0 = sorted(fits[0.0], key=lambda n: -fits[0.0][n])
    ranking_2 = sorted(fits[2.0], key=lambda n: -fits[2.0][n])
    assert ranking_0 == ranking_2
