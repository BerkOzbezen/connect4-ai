"""M6 Bolum 4: threat / parity (zugzwang) analysis.

Classic Connect Four theory: with perfect play, odd-row threats favor the
first player and even-row threats favor the second. This buckets the test
set by threat/parity labels (c4.eval.threats.classify_position) and reports
each agent's OMR-weak (nontrivial) within each bucket, to see whether
learned agents pick up on this structure at all.

Estimated full run time: ~10-15 min (7 agents x 7 overlapping groups on the
~4000-position final split; TD/AZ depth/sims kept modest to stay bounded).

Usage:
    python scripts/exp_threats.py
    python scripts/exp_threats.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.checkpoints import latest_checkpoint  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.threats import classify_position  # noqa: E402

GROUPS = ["p1_odd", "p1_even", "p1_any", "p2_odd", "p2_even", "p2_any", "no_threat"]
FIELDS = ["agent", "group", "n", "omr_weak_nontrivial"]


def build_agents(seed: int, smoke: bool) -> dict:
    device = default_device()
    agents = {
        "random": RandomAgent(seed=seed),
        "heuristic": HeuristicAgent(seed=seed),
        "minimax2": MinimaxAgent(depth=2, seed=seed),
        "minimax6": MinimaxAgent(depth=6, seed=seed),
    }
    if smoke:
        return agents

    try:
        td_ckpt = latest_checkpoint("runs/td_cnn_run1")
        agents["td_cnn"] = TDAgent.from_checkpoint(td_ckpt, depth=1, device=device, seed=seed, name="td_cnn")
    except FileNotFoundError:
        print("note: runs/td_cnn_run1 not found, skipping td_cnn")

    try:
        az_ckpt = latest_checkpoint("runs/az_run2_long")
        agents["az_mcts"] = AZAgent.from_checkpoint(az_ckpt, sims=50, device=device, seed=seed, name="az_mcts")
    except FileNotFoundError:
        print("note: runs/az_run2_long not found, skipping az_mcts")

    return agents


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: threat/parity analysis")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--out-csv", type=str, default="runs/m6/threats.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:40]
    else:
        testset = load_split(args.testset, split=args.split)
    print(f"testset: {len(testset)} positions")

    labels = [classify_position(Board.from_moves(r["moves"])) for r in testset]
    groups = {g: [r for r, lbl in zip(testset, labels) if lbl[g]] for g in GROUPS}
    for g in GROUPS:
        print(f"  group {g:10s}: n={len(groups[g])}")

    agents = build_agents(args.seed, args.smoke)

    rows = []
    for name, agent in agents.items():
        t0 = time.perf_counter()
        for g in GROUPS:
            subset = groups[g]
            if not subset:
                rows.append({"agent": name, "group": g, "n": 0, "omr_weak_nontrivial": None})
                continue
            res = evaluate_omr(agent, subset)
            rows.append({"agent": name, "group": g, "n": res["n"], "omr_weak_nontrivial": res["omr_weak_nontrivial"]})
        print(f"{name}: done [{time.perf_counter()-t0:.1f}s]")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
