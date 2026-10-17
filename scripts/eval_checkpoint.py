"""Full evaluation of a single TD checkpoint: OMR on the full test set
(overall, per-phase, nontrivial, error types), vs_solver, and matches
against the other baseline agents.

Usage:
    python scripts/eval_checkpoint.py runs/td_cnn_run1/ckpt_300000.pt --depth 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.agents.td_agent import TDAgent  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.testset import load_testset  # noqa: E402
from c4.eval.tournament import play_match, tally_results, vs_solver  # noqa: E402
from c4.solver import Solver  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Full evaluation of a TD checkpoint")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--games", type=int, default=20, help="games per pair vs baselines")
    parser.add_argument("--vs-solver-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    testset = load_testset(Path(args.testset))
    print(f"testset: {args.testset} ({len(testset)} pozisyon)")

    with Solver() as solver:
        td_agent = TDAgent.from_checkpoint(Path(args.checkpoint), depth=args.depth, seed=args.seed, name="td")
        baselines = {
            "random": RandomAgent(seed=args.seed),
            "heuristic": HeuristicAgent(seed=args.seed),
            "minimax2": MinimaxAgent(depth=2, seed=args.seed),
            "minimax4": MinimaxAgent(depth=4, seed=args.seed),
            "minimax6": MinimaxAgent(depth=6, seed=args.seed),
        }
        solver_agent = SolverAgent(solver, seed=args.seed)

        print("\n=== OMR (tam test seti) ===")
        omr = evaluate_omr(td_agent, testset)
        print(f"n={omr['n']}")
        print(f"omr_weak            = {omr['omr_weak']:.3f}")
        print(f"omr_weak_nontrivial = {omr['omr_weak_nontrivial']:.3f}  (n={omr['n_nontrivial_weak']})")
        print(f"omr_strong            = {omr['omr_strong']:.3f}")
        print(f"omr_strong_nontrivial = {omr['omr_strong_nontrivial']:.3f}  (n={omr['n_nontrivial_strong']})")
        print("asama bazli:")
        for phase, stats in omr["by_phase"].items():
            print(f"  {phase:9s} omr_weak={stats['omr_weak']:.3f} omr_strong={stats['omr_strong']:.3f} n={stats['n']}")
        print(f"hata turleri: {omr['errors']}")
        print(f"avg_move_time = {omr['avg_move_time'] * 1000:.2f} ms")

        print("\n=== vs solver ===")
        stats = vs_solver(td_agent, solver_agent, args.vs_solver_n)
        print(f"as_first={stats['as_first']} as_second={stats['as_second']}")

        print("\n=== maclar ===")
        for name, agent in baselines.items():
            results = play_match(td_agent, agent, n_games=args.games, seed=args.seed)
            wins, draws, losses = tally_results(results, td_agent.name)
            print(f"td vs {name:10s}: {wins}-{draws}-{losses}")


if __name__ == "__main__":
    main()
