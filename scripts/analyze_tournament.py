"""M7 Bolum 1: corrected Elo, pairwise W/D/L matrix + heatmap, and the
TD-vs-AZ opening-balance hypothesis -- all computed directly from the
already-played runs/m6/tournament/matches.csv. No games are replayed.

Why the correction: the M6 final tournament's bootstrap Elo CIs blew up
(~9400 for almost every agent's upper bound) because "random" has only 2
real recorded wins total, both against "heuristic"; any bootstrap
resample that doesn't happen to draw those 2 games makes random a
complete-sweep loser against everyone, which sends the Bradley-Terry MM
fit toward +/-infinity (see c4/eval/elo.py's module docstring and
test_virtual_draws_prior_tames_near_sweep_ci_blowup). The fix is a
virtual-draw prior: add ``--virtual-draws`` worth of a drawn game to
every pair that was actually played. random stays pinned at 0 (the
anchor). A sensitivity sweep over 0.5/1/2 checks the ranking doesn't
depend on the exact prior strength.

Usage:
    python scripts/analyze_tournament.py
    python scripts/analyze_tournament.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from c4.board import Board  # noqa: E402
from c4.eval.elo import aggregate_matchups, bootstrap_elo_ci, compute_elo_aggregated  # noqa: E402
from c4.eval.tournament import GameResult  # noqa: E402
from c4.solver import Solver  # noqa: E402
import scripts.plotting_common  # noqa: E402,F401 -- sets a Turkish-safe font via matplotlib rcParams

SENSITIVITY_PRIORS = (0.5, 1.0, 2.0)
PRIMARY_PRIOR = 1.0


def load_matches(path: Path) -> list[GameResult]:
    results = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            opening = tuple(int(c) for c in row["opening"].split()) if row["opening"] else ()
            winner_seat = int(row["winner_seat"]) if row["winner_seat"] else None
            results.append(
                GameResult(
                    first_player=row["first"],
                    second_player=row["second"],
                    winner=row["winner"] or None,
                    winner_seat=winner_seat,
                    num_moves=int(row["num_moves"]),
                    opening=opening,
                )
            )
    return results


def pairwise_matrix(results: list[GameResult], names: list[str]) -> dict[tuple[str, str], dict]:
    """{(row_agent, col_agent): {w, d, l, n, score_pct}} aggregated over
    both colors, from row_agent's perspective."""
    raw: dict[tuple[str, str], list[int]] = {(a, b): [0, 0, 0] for a in names for b in names if a != b}
    for r in results:
        a, b = r.first_player, r.second_player
        if (a, b) not in raw:
            continue
        if r.winner_seat is None:
            raw[(a, b)][1] += 1
            raw[(b, a)][1] += 1
        elif r.winner_seat == 1:
            raw[(a, b)][0] += 1
            raw[(b, a)][2] += 1
        else:
            raw[(a, b)][2] += 1
            raw[(b, a)][0] += 1

    out = {}
    for (a, b), (w, d, l) in raw.items():
        n = w + d + l
        out[(a, b)] = {"w": w, "d": d, "l": l, "n": n, "score_pct": (w + 0.5 * d) / n if n else None}
    return out


def write_pairwise_csv(matrix: dict, names: list[str], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "opponent", "w", "d", "l", "n", "score_pct"])
        for a in names:
            for b in names:
                if a == b:
                    continue
                m = matrix[(a, b)]
                writer.writerow([a, b, m["w"], m["d"], m["l"], m["n"], m["score_pct"]])


def plot_pairwise_heatmap(matrix: dict, names: list[str], out_path: Path) -> None:
    n = len(names)
    grid = np.full((n, n), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a == b:
                continue
            pct = matrix[(a, b)]["score_pct"]
            if pct is not None:
                grid[i, j] = 100.0 * pct

    fig, ax = plt.subplots(figsize=(0.55 * n + 2, 0.55 * n + 2))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("rakip")
    ax.set_ylabel("ajan (satır, Elo sırasına göre)")
    ax.set_title("İkili karşılaşma puan yüzdesi -- Elo sırasına göre", fontsize=11)
    for i in range(n):
        for j in range(n):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=ax, label="puan % (G=100, B=50, M=0)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def classify_opening_balance(solver: Solver, opening: tuple[int, ...]) -> str:
    """"dengeli": the position is a theoretical draw with perfect play.
    "biased": one side already has a forced win/loss before either agent
    has made a real decision."""
    board = Board.empty()
    for col in opening:
        board = board.play(col)
    scores = solver.analyze(board)
    legal_scores = [s for s in scores.values() if s is not None]
    return "dengeli" if max(legal_scores) == 0 else "biased"

def opening_hypothesis(
    results: list[GameResult], balance: dict[tuple[int, ...], str], td_names: set[str], az_names: set[str]
) -> list[dict]:
    """Classic theory check: does TD (trained on randomly-opened self-play
    games) hold up better than AZ (trained purely from the empty board)
    on unusual/imbalanced openings? Groups every TD-vs-AZ game by its
    shared opening's solver balance and reports TD's score%."""
    groups: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for r in results:
        a, b = r.first_player, r.second_player
        if a in td_names and b in az_names:
            td_is_first = True
        elif a in az_names and b in td_names:
            td_is_first = False
        else:
            continue
        if r.winner_seat is None:
            score = 0.5
        elif (td_is_first and r.winner_seat == 1) or (not td_is_first and r.winner_seat == 2):
            score = 1.0
        else:
            score = 0.0
        grp = balance[r.opening]
        groups[grp][0] += score
        groups[grp][1] += 1

    return [
        {"group": g, "td_score_pct": (s / n) if n else None, "n_games": n}
        for g, (s, n) in sorted(groups.items())
    ]


def elo_sensitivity(aggregated, anchor: str, epochs: int, priors=SENSITIVITY_PRIORS) -> list[dict]:
    rows = []
    for prior in priors:
        fitted = compute_elo_aggregated(aggregated, anchor=anchor, epochs=epochs, virtual_draws=prior)
        for name, rating in fitted.items():
            rows.append({"virtual_draws": prior, "agent": name, "elo": rating})
    return rows


def rankings_agree(rows: list[dict], priors=SENSITIVITY_PRIORS) -> bool:
    by_prior: dict[float, dict[str, float]] = defaultdict(dict)
    for r in rows:
        by_prior[r["virtual_draws"]][r["agent"]] = r["elo"]
    rankings = [sorted(d, key=lambda n: -d[n]) for d in by_prior.values()]
    return all(r == rankings[0] for r in rankings)


def main() -> None:
    parser = argparse.ArgumentParser(description="M7: corrected Elo + pairwise matrix + opening hypothesis")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--matches-csv", type=str, default="runs/m6/tournament/matches.csv")
    parser.add_argument("--anchor", type=str, default="random")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--elo-epochs", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default="runs/m7")
    parser.add_argument("--out-fig", type=str, default="reports/figures/pairwise_heatmap.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.smoke:
        results = [
            GameResult("random", "heuristic", "random", 1, 20, (3, 3)),
            GameResult("heuristic", "random", "heuristic", 1, 20, (3, 3)),
            GameResult("random", "minimax2", "minimax2", 2, 20, (2, 4)),
            GameResult("minimax2", "random", "minimax2", 1, 20, (2, 4)),
            GameResult("heuristic", "minimax2", "minimax2", 2, 20, (0, 1)),
            GameResult("minimax2", "heuristic", "minimax2", 1, 20, (0, 1)),
        ]
        n_bootstrap, elo_epochs = 20, 50
    else:
        results = load_matches(Path(args.matches_csv))
        n_bootstrap, elo_epochs = args.n_bootstrap, args.elo_epochs
    print(f"matches: {len(results)} games")

    names = sorted({r.first_player for r in results} | {r.second_player for r in results})
    aggregated = aggregate_matchups(results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- corrected Elo (primary prior) + bootstrap CI ---
    elo_point = compute_elo_aggregated(aggregated, anchor=args.anchor, epochs=elo_epochs, virtual_draws=PRIMARY_PRIOR)
    ci = bootstrap_elo_ci(
        aggregated, anchor=args.anchor, n_bootstrap=n_bootstrap, epochs=elo_epochs, seed=args.seed,
        virtual_draws=PRIMARY_PRIOR,
    )
    with (out_dir / "elo_corrected.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "elo", "ci_lo", "ci_hi"])
        for name, rating in sorted(elo_point.items(), key=lambda kv: -kv[1]):
            lo, hi = ci.get(name, (None, None))
            writer.writerow([name, rating, lo, hi])
    print(f"saved: {out_dir}/elo_corrected.csv (virtual_draws={PRIMARY_PRIOR})")

    # --- sensitivity sweep ---
    sens_rows = elo_sensitivity(aggregated, args.anchor, elo_epochs)
    with (out_dir / "elo_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["virtual_draws", "agent", "elo"])
        writer.writeheader()
        writer.writerows(sens_rows)
    agree = rankings_agree(sens_rows)
    print(f"saved: {out_dir}/elo_sensitivity.csv (ranking stable across priors: {agree})")

    # --- pairwise matrix + heatmap (Elo order: strongest first, top-left) ---
    names_by_elo = sorted(names, key=lambda n: -elo_point.get(n, float("-inf")))
    matrix = pairwise_matrix(results, names_by_elo)
    write_pairwise_csv(matrix, names_by_elo, out_dir / "pairwise_matrix.csv")
    plot_pairwise_heatmap(matrix, names_by_elo, Path(args.out_fig))
    print(f"saved: {out_dir}/pairwise_matrix.csv, {args.out_fig}")

    # --- opening-balance hypothesis (TD vs AZ) ---
    # Exactly the pairing the hypothesis is about: td_cnn_d1/d3 (saw
    # random openings during self-play) vs az_s50/az_s200 (self-play
    # always started from the empty board). td_linear and az@82dk are
    # deliberately excluded -- they're not part of this comparison.
    td_names = {n for n in ("td_cnn_d1", "td_cnn_d3") if n in names}
    az_names = {n for n in ("az_s50", "az_s200") if n in names}
    if td_names and az_names:
        with Solver() as solver:
            openings = sorted({r.opening for r in results})
            balance = {o: classify_opening_balance(solver, o) for o in openings}
        hyp_rows = opening_hypothesis(results, balance, td_names, az_names)
        with (out_dir / "opening_hypothesis.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "td_score_pct", "n_games"])
            writer.writeheader()
            writer.writerows(hyp_rows)
        print(f"saved: {out_dir}/opening_hypothesis.csv")
        for row in hyp_rows:
            print(f"  {row['group']:10s} td_score_pct={row['td_score_pct']} n={row['n_games']}")
    else:
        print("note: no TD/AZ name pairs found, skipping opening hypothesis")


if __name__ == "__main__":
    main()
