"""M8.5 win-probability investigation: reproduces the "indicator shows %99
right as Berk loses" bug report by playing the solver (optimal, seeded
random among best moves) as red/player 1 against az_s200 as yellow/player 2,
and recording -- for every one of yellow's moves -- the solver's true
scores, the move picked, the network's raw value, the search (visit-
weighted root Q) value, and the percentage the indicator would show.

Usage:
    python scripts/analyze_win_estimate.py --seed 0
    python scripts/analyze_win_estimate.py --seed 0 --games 3 --out runs/m8/win_estimate.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.board import WIDTH, Board  # noqa: E402
from c4.eval.checkpoints import latest_checkpoint  # noqa: E402
from c4.solver import Solver  # noqa: E402
from demo.win_estimate import compute_win_pct  # noqa: E402

TIME_BUDGET_S = 110  # stay under the 2-minute cap with margin


def search_value_from_analysis(info: dict) -> float | None:
    """Visit-weighted root Q from `AZAgent.analyze()`'s own output, in the
    analyzed player's perspective -- same formula as win_estimate.py's
    az_mcts branch, duplicated here because we want it even for moves we
    don't otherwise run compute_win_pct on (none, currently, but keeps the
    CSV column self-explanatory without reaching into win_estimate's
    internals)."""
    visits, q = info["visits"], info["q"]
    pairs = [(q[c], visits[c]) for c in range(WIDTH) if q[c] is not None and visits[c]]
    total_n = sum(n for _, n in pairs)
    if total_n == 0:
        return None
    return sum(qc * n for qc, n in pairs) / total_n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("runs/m8/win_estimate.csv"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    az = AZAgent.from_checkpoint(
        latest_checkpoint(Path("runs/az_run2_long")), sims=200, seed=args.seed, name="az_s200"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t_start = time.perf_counter()
    games_played = 0

    with Solver() as solver:
        red = SolverAgent(solver, seed=rng.randrange(2**31))

        for game_idx in range(args.games):
            if time.perf_counter() - t_start > TIME_BUDGET_S:
                print(f"time budget reached, stopping after {games_played} games")
                break

            board = Board.empty()
            while not board.is_terminal():
                if board.current_player == 1:
                    board = board.play(red.select_move(board))
                    continue

                # Yellow (az_s200) to move -- record everything.
                legal = board.legal_moves()
                solver_scores = solver.analyze(board)
                info = az.analyze(board)
                move = max(range(WIDTH), key=lambda c: (info["visits"] or [0] * WIDTH)[c])
                search_value = search_value_from_analysis(info)
                analysis = {"kind": "az_mcts", "visits": info["visits"], "q": info["q"], "value": info["value"]}
                indicator = compute_win_pct(analysis, move)

                rows.append(
                    {
                        "game": game_idx,
                        "ply": board.num_moves,
                        "moves_so_far": "".join(str(c) for c in board.moves),
                        "legal_cols": ";".join(str(c) for c in legal),
                        "solver_scores": ";".join(
                            "" if solver_scores[c] is None else str(solver_scores[c]) for c in range(WIDTH)
                        ),
                        "solver_best_cols": ";".join(str(c) for c in solver.best_moves(board)),
                        "selected_move": move,
                        "raw_value": round(info["value"], 4),
                        "search_value": round(search_value, 4) if search_value is not None else "",
                        "indicator_primary_pct": indicator["primary_pct"] if indicator else "",
                        "indicator_secondary_pct": indicator["secondary_pct"] if indicator else "",
                        "solver_outcome_for_yellow": solver.outcome(board),  # +1/0/-1, mover's perspective
                    }
                )
                board = board.play(move)

            games_played += 1
            print(f"game {game_idx}: {len(board.moves)} plies, result={board.result()!r} (from last mover's view)")

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - t_start
    print(f"wrote {len(rows)} rows ({games_played} games) to {args.out} in {elapsed:.1f}s")

    # -- summary ------------------------------------------------------------
    overconfident = [
        r
        for r in rows
        if r["raw_value"] > 0.8 and r["solver_outcome_for_yellow"] < 0
    ]
    print(f"\nraw value > 0.8 while theoretically LOST: {len(overconfident)} position(s)")
    for r in overconfident:
        print(
            f"  game {r['game']} ply {r['ply']} ({len(r['moves_so_far'])} taş): "
            f"raw_value={r['raw_value']}, search_value={r['search_value']}, "
            f"indicator would show %{r['indicator_primary_pct']} (sezgi %{r['indicator_secondary_pct']})"
        )

    # Zugzwang check: on each game's LAST yellow-move row, were ALL legal
    # moves losing (solver score < 0 for every column)?
    last_yellow_row_per_game: dict[int, dict] = {}
    for r in rows:
        last_yellow_row_per_game[r["game"]] = r
    print("\nlast yellow move per game -- all legal moves losing (zugzwang)?")
    for game_idx, r in sorted(last_yellow_row_per_game.items()):
        scores = [s for s in r["solver_scores"].split(";") if s != ""]
        all_losing = all(int(s) < 0 for s in scores)
        print(f"  game {game_idx} ply {r['ply']}: scores={r['solver_scores']} all_losing={all_losing}")


if __name__ == "__main__":
    main()
