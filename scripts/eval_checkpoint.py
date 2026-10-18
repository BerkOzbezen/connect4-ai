"""Full evaluation of a single checkpoint (TD or AZ, auto-detected): OMR on
the full test set (overall, per-phase, nontrivial, error types), vs_solver,
and matches against the other baseline agents.

Usage:
    python scripts/eval_checkpoint.py runs/td_cnn_run1/ckpt_300000.pt --depth 1
    python scripts/eval_checkpoint.py runs/az_run1/ckpt_300000.pt --sims 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.agents.td_agent import TDAgent  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.tournament import play_match, tally_results, vs_solver  # noqa: E402
from c4.solver import Solver  # noqa: E402


def _detect_kind(checkpoint_path: Path) -> str:
    """"td" or "az", by peeking at the saved checkpoint's keys (TD saves an
    "arch" field for its cnn/linear choice; AZ checkpoints have none)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return "td" if "arch" in ckpt else "az"


def main() -> None:
    parser = argparse.ArgumentParser(description="Full evaluation of a TD or AZ checkpoint")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--depth", type=int, default=1, help="TDAgent search depth")
    parser.add_argument("--sims", type=int, default=100, help="AZAgent MCTS simulations (0 = raw policy)")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument(
        "--split", type=str, default="final", choices=("all", "dev", "final"),
        help="which part of --testset to report OMR on (default: final, i.e. excluding the "
        "1000-position 'dev' subset used for monitoring during training)",
    )
    parser.add_argument("--games", type=int, default=20, help="games per pair vs baselines")
    parser.add_argument("--vs-solver-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    kind = _detect_kind(checkpoint_path)
    print(f"checkpoint kind: {kind}")

    testset = load_split(args.testset, split=args.split)
    print(f"testset: {args.testset} split={args.split} ({len(testset)} pozisyon)")

    with Solver() as solver:
        if kind == "td":
            agent = TDAgent.from_checkpoint(checkpoint_path, depth=args.depth, seed=args.seed, name="agent")
        else:
            agent = AZAgent.from_checkpoint(checkpoint_path, sims=args.sims, seed=args.seed, name="agent")

        baselines = {
            "random": RandomAgent(seed=args.seed),
            "heuristic": HeuristicAgent(seed=args.seed),
            "minimax2": MinimaxAgent(depth=2, seed=args.seed),
            "minimax4": MinimaxAgent(depth=4, seed=args.seed),
            "minimax6": MinimaxAgent(depth=6, seed=args.seed),
        }
        solver_agent = SolverAgent(solver, seed=args.seed)

        print(f"\n=== OMR ({args.split} split) ===")
        omr = evaluate_omr(agent, testset)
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
        stats = vs_solver(agent, solver_agent, args.vs_solver_n)
        print(f"as_first={stats['as_first']} as_second={stats['as_second']}")

        print("\n=== maclar ===")
        for name, baseline_agent in baselines.items():
            results = play_match(agent, baseline_agent, n_games=args.games, seed=args.seed)
            wins, draws, losses = tally_results(results, agent.name)
            print(f"agent vs {name:10s}: {wins}-{draws}-{losses}")


if __name__ == "__main__":
    main()
