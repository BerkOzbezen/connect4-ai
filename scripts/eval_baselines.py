"""Evaluate the baseline agents: OMR against a solver-labeled test set,
vs_solver results, a round-robin tournament, and Elo ratings.

Usage:
    python scripts/eval_baselines.py --testset data/testset_v1.jsonl --games 40

Writes CSVs to runs/baselines_<timestamp>/ (omr.csv, vs_solver.csv,
matches.csv, elo.csv) and prints a single summary markdown table.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.eval.elo import compute_elo  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.tournament import play_match, tally_results, vs_solver  # noqa: E402
from c4.solver import Solver  # noqa: E402


def build_agents(solver: Solver, seed: int) -> dict:
    return {
        "random": RandomAgent(seed=seed),
        "heuristic": HeuristicAgent(seed=seed),
        "minimax2": MinimaxAgent(depth=2, seed=seed),
        "minimax4": MinimaxAgent(depth=4, seed=seed),
        "minimax6": MinimaxAgent(depth=6, seed=seed),
        "solver": SolverAgent(solver, seed=seed),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline Connect Four agents")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument(
        "--split", type=str, default="final", choices=("all", "dev", "final"),
        help="which part of --testset to report OMR on (default: final)",
    )
    parser.add_argument("--games", type=int, default=40, help="round-robin games per pair")
    parser.add_argument("--vs-solver-n", type=int, default=20, help="games per color vs solver")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    testset = load_split(args.testset, split=args.split)
    print(f"testset: {args.testset} split={args.split} ({len(testset)} pozisyon)")

    run_dir = Path(args.out) / f"baselines_{datetime.now():%Y%m%d_%H%M%S}"

    with Solver() as solver:
        agents = build_agents(solver, args.seed)
        solver_agent = agents["solver"]

        # -- OMR --------------------------------------------------------
        omr_rows = []
        print("\n=== OMR ===")
        for name, agent in agents.items():
            t0 = time.perf_counter()
            res = evaluate_omr(agent, testset)
            dt = time.perf_counter() - t0
            print(
                f"{name:10s} omr_weak={res['omr_weak']:.3f} omr_strong={res['omr_strong']:.3f} "
                f"(nontrivial weak={res['omr_weak_nontrivial']:.3f} "
                f"strong={res['omr_strong_nontrivial']:.3f}) avg_t={res['avg_move_time']*1000:.1f}ms "
                f"[{dt:.1f}s]"
            )
            row = {
                "agent": name,
                "n": res["n"],
                "omr_weak": res["omr_weak"],
                "omr_strong": res["omr_strong"],
                "omr_weak_nontrivial": res["omr_weak_nontrivial"],
                "omr_strong_nontrivial": res["omr_strong_nontrivial"],
                "avg_move_time_ms": res["avg_move_time"] * 1000 if res["avg_move_time"] else None,
                "win_to_draw": res["errors"]["win_to_draw"],
                "win_to_loss": res["errors"]["win_to_loss"],
                "draw_to_loss": res["errors"]["draw_to_loss"],
            }
            for phase, stats in res["by_phase"].items():
                row[f"{phase}_omr_weak"] = stats["omr_weak"]
                row[f"{phase}_omr_strong"] = stats["omr_strong"]
            omr_rows.append(row)

        # n_nontrivial_* are testset properties (same for every agent).
        n = omr_rows[0]["n"]
        n_nt_weak = res["n_nontrivial_weak"]
        n_nt_strong = res["n_nontrivial_strong"]
        print(
            f"\ntrivial (weak):   {n - n_nt_weak}/{n} ({(n - n_nt_weak) / n:.1%})"
            f"\ntrivial (strong): {n - n_nt_strong}/{n} ({(n - n_nt_strong) / n:.1%})"
        )

        # -- vs solver ----------------------------------------------------
        vs_solver_rows = []
        print("\n=== vs solver ===")
        for name, agent in agents.items():
            if name == "solver":
                stats = vs_solver(solver_agent, SolverAgent(solver, seed=args.seed + 1), args.vs_solver_n)
            else:
                stats = vs_solver(agent, solver_agent, args.vs_solver_n)
            print(f"{name:10s} as_first={stats['as_first']} as_second={stats['as_second']}")
            vs_solver_rows.append(
                {
                    "agent": name,
                    "n": args.vs_solver_n,
                    "first_win": stats["as_first"]["win"],
                    "first_draw": stats["as_first"]["draw"],
                    "first_loss": stats["as_first"]["loss"],
                    "second_win": stats["as_second"]["win"],
                    "second_draw": stats["as_second"]["draw"],
                    "second_loss": stats["as_second"]["loss"],
                }
            )

        # -- round-robin tournament + elo ---------------------------------
        print("\n=== round-robin ===")
        all_results = []
        match_rows = []
        names = list(agents.keys())
        for name_a, name_b in itertools.combinations(names, 2):
            t0 = time.perf_counter()
            results = play_match(agents[name_a], agents[name_b], n_games=args.games, seed=args.seed)
            dt = time.perf_counter() - t0
            all_results.extend(results)
            wins_a, draws, wins_b = tally_results(results, agents[name_a].name)
            print(f"{name_a:10s} vs {name_b:10s}: {wins_a}-{draws}-{wins_b} [{dt:.1f}s]")
            for r in results:
                match_rows.append(
                    {
                        "first_player": r.first_player,
                        "second_player": r.second_player,
                        "winner": r.winner if r.winner is not None else "",
                        "num_moves": r.num_moves,
                        "opening": "".join(str(c) for c in r.opening),
                    }
                )

    elo = compute_elo(all_results, anchor="random")
    elo_rows = [{"agent": name, "elo": rating} for name, rating in sorted(elo.items(), key=lambda kv: -kv[1])]

    write_csv(run_dir / "omr.csv", omr_rows)
    write_csv(run_dir / "vs_solver.csv", vs_solver_rows)
    write_csv(run_dir / "matches.csv", match_rows)
    write_csv(run_dir / "elo.csv", elo_rows)
    print(f"\nCSV'ler: {run_dir}")

    # -- summary table --------------------------------------------------
    omr_by_name = {r["agent"]: r for r in omr_rows}
    vs_by_name = {r["agent"]: r for r in vs_solver_rows}
    print(
        "\n| agent | Elo | OMR-weak | OMR-weak (nontrivial) | OMR-strong | "
        "OMR-strong (nontrivial) | vs-solver 1st (G/B/M) | vs-solver 2nd (G/B/M) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for row in elo_rows:
        name = row["agent"]
        o = omr_by_name.get(name)
        v = vs_by_name.get(name)
        omr_w = f"{o['omr_weak']:.3f}" if o else "-"
        omr_w_nt = f"{o['omr_weak_nontrivial']:.3f}" if o else "-"
        omr_s = f"{o['omr_strong']:.3f}" if o else "-"
        omr_s_nt = f"{o['omr_strong_nontrivial']:.3f}" if o else "-"
        vs1 = f"{v['first_win']}/{v['first_draw']}/{v['first_loss']}" if v else "-"
        vs2 = f"{v['second_win']}/{v['second_draw']}/{v['second_loss']}" if v else "-"
        print(f"| {name} | {row['elo']:.0f} | {omr_w} | {omr_w_nt} | {omr_s} | {omr_s_nt} | {vs1} | {vs2} |")


if __name__ == "__main__":
    main()
