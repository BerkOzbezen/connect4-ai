"""M6 Bolum 2: search-scaling experiment.

For three search families (TD-CNN + alpha-beta, AZ + MCTS, hand-written-eval
minimax), sweep a search-budget parameter and measure OMR-weak/strong
(nontrivial) vs. average ms/move on the "final" test split. Writes
runs/m6/search_scaling.csv and reports/figures/search_scaling.png.

Estimated full run time: ~20-30 min (dominated by AZ sims=400 and TD-CNN
depth=4, both on the full ~4000-position final split).

Usage:
    python scripts/exp_search_scaling.py
    python scripts/exp_search_scaling.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.base import Agent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.td_agent import default_device  # noqa: E402
from c4.agents.td_net import build_net  # noqa: E402
from c4.agents.td_net import evaluate_boards as td_evaluate_boards  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.checkpoints import latest_checkpoint  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402


class BatchedLeafTDAgent(Agent):
    """Negamax + alpha-beta over a TD value net, like TDAgent, but every
    node's *children* are value-evaluated in a single batched network call
    the moment they become leaves (depth remaining == 0), instead of one
    board at a time -- this is what makes depth 3-4 tractable (the leaf
    layer dominates node count, so batching it is what matters)."""

    name = "td_batched"

    def __init__(self, net, device: torch.device, depth: int, seed: Optional[int] = None, name: Optional[str] = None):
        self.net = net
        self.device = device
        self.depth = depth
        self.rng = random.Random(seed)
        self.last_move_time: Optional[float] = None
        if name is not None:
            self.name = name

    def _leaf_values(self, children: list[tuple[int, Board]]) -> dict[int, float]:
        """-V(child) for every child, from the PARENT's perspective, using
        one batched network call for all non-terminal children."""
        non_terminal = [(c, cb) for c, cb in children if not cb.is_terminal()]
        value_map: dict[int, float] = {}
        if non_terminal:
            boards = [cb for _, cb in non_terminal]
            values = td_evaluate_boards(self.net, boards, self.device).detach().cpu().tolist()
            for (c, _), v in zip(non_terminal, values):
                value_map[c] = -v
        for c, cb in children:
            if cb.is_terminal():
                value_map[c] = -float(cb.result())
        return value_map

    def _negamax(self, board: Board, depth: int, alpha: float, beta: float) -> float:
        if board.is_terminal():
            return float(board.result())
        children = [(c, board.play(c)) for c in board.legal_moves()]
        if depth == 1:
            scores = self._leaf_values(children)
            best = -math.inf
            for c, _ in children:
                s = scores[c]
                if s > best:
                    best = s
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        best = -math.inf
        for _, cb in children:
            s = -self._negamax(cb, depth - 1, -beta, -alpha)
            if s > best:
                best = s
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def move_scores(self, board: Board) -> dict[int, float]:
        if self.depth == 1:
            children = [(c, board.play(c)) for c in board.legal_moves()]
            return self._leaf_values(children)
        scores = {}
        for c in board.legal_moves():
            child = board.play(c)
            scores[c] = -self._negamax(child, self.depth - 1, -math.inf, math.inf)
        return scores

    def select_move(self, board: Board) -> int:
        t0 = time.perf_counter()
        scores = self.move_scores(board)
        self.last_move_time = time.perf_counter() - t0
        best = max(scores.values())
        best_cols = [c for c, s in scores.items() if s == best]
        return self.rng.choice(best_cols)


FIELDS = ["family", "param", "n", "omr_weak_nontrivial", "omr_strong_nontrivial", "ms_per_move"]


def _row(family: str, param, res: dict) -> dict:
    return {
        "family": family,
        "param": param,
        "n": res["n"],
        "omr_weak_nontrivial": res["omr_weak_nontrivial"],
        "omr_strong_nontrivial": res["omr_strong_nontrivial"],
        "ms_per_move": (res["avg_move_time"] or 0.0) * 1000,
    }


def run_experiment(
    testset: list[dict],
    td_net,
    td_device,
    az_net,
    az_device,
    td_depths: list[int],
    az_sims_list: list[int],
    minimax_depths: list[int],
    seed: int = 0,
) -> list[dict]:
    rows: list[dict] = []

    for depth in td_depths:
        t0 = time.perf_counter()
        agent = BatchedLeafTDAgent(td_net, td_device, depth, seed=seed, name=f"td_cnn_d{depth}")
        res = evaluate_omr(agent, testset)
        rows.append(_row("td_cnn_alphabeta", depth, res))
        print(f"td_cnn depth={depth}: omr_weak_nt={res['omr_weak_nontrivial']:.3f} "
              f"ms/move={res['avg_move_time']*1000:.2f} [{time.perf_counter()-t0:.1f}s]")

    for sims in az_sims_list:
        t0 = time.perf_counter()
        agent = AZAgent(az_net, device=az_device, sims=sims, seed=seed, name=f"az_s{sims}")
        res = evaluate_omr(agent, testset)
        rows.append(_row("az_mcts", sims, res))
        print(f"az sims={sims}: omr_weak_nt={res['omr_weak_nontrivial']:.3f} "
              f"ms/move={res['avg_move_time']*1000:.2f} [{time.perf_counter()-t0:.1f}s]")

    for depth in minimax_depths:
        t0 = time.perf_counter()
        agent = MinimaxAgent(depth=depth, seed=seed, name=f"minimax{depth}")
        res = evaluate_omr(agent, testset)
        rows.append(_row("minimax", depth, res))
        print(f"minimax depth={depth}: omr_weak_nt={res['omr_weak_nontrivial']:.3f} "
              f"ms/move={res['avg_move_time']*1000:.2f} [{time.perf_counter()-t0:.1f}s]")

    return rows


def plot(rows: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    families = {
        "td_cnn_alphabeta": ("TD-CNN + alpha-beta", "#1b9e77", "o"),
        "az_mcts": ("AZ + MCTS", "#d95f02", "s"),
        "minimax": ("Minimax (hand-eval)", "#7570b3", "^"),
    }
    for family, (label, color, marker) in families.items():
        pts = sorted((r for r in rows if r["family"] == family), key=lambda r: r["ms_per_move"])
        if not pts:
            continue
        xs = [max(r["ms_per_move"], 1e-3) for r in pts]
        ys = [r["omr_weak_nontrivial"] for r in pts]
        ax.plot(xs, ys, marker=marker, color=color, label=label)
        for r, x, y in zip(pts, xs, ys):
            ax.annotate(str(r["param"]), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)

    ax.set_xscale("log")
    ax.set_xlabel("ms / move (log scale)")
    ax.set_ylabel("OMR-weak (nontrivial)")
    ax.set_title("Search-budget scaling: accuracy vs. time per move")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: search-budget scaling experiment")
    parser.add_argument("--smoke", action="store_true", help="tiny/fast sanity-check mode")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--td-run", type=str, default="runs/td_cnn_run1")
    parser.add_argument("--az-run", type=str, default="runs/az_run2_long")
    parser.add_argument("--out-csv", type=str, default="runs/m6/search_scaling.csv")
    parser.add_argument("--out-fig", type=str, default="reports/figures/search_scaling.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
        td_net = build_net("cnn").to(device)
        az_net = AZNet(channels=16, res_blocks=2).to(device)
        td_depths = [1, 2]
        az_sims_list = [0, 10]
        minimax_depths = [2]
    else:
        testset = load_split(args.testset, split=args.split)
        td_ckpt = torch.load(latest_checkpoint(args.td_run), map_location=device, weights_only=False)
        td_net = build_net(td_ckpt["arch"]).to(device)
        td_net.load_state_dict(td_ckpt["model_state"])
        az_ckpt_path = latest_checkpoint(args.az_run)
        az_ckpt = torch.load(az_ckpt_path, map_location=device, weights_only=False)
        az_cfg = az_ckpt.get("config", {})
        az_net = AZNet(channels=az_cfg.get("channels", 64), res_blocks=az_cfg.get("res_blocks", 5)).to(device)
        az_net.load_state_dict(az_ckpt["model_state"])
        print(f"td checkpoint: {latest_checkpoint(args.td_run)}")
        print(f"az checkpoint: {az_ckpt_path}")
        td_depths = [1, 2, 3, 4]
        az_sims_list = [0, 25, 50, 100, 200, 400]
        minimax_depths = [2, 4, 6]

    td_net.eval()
    az_net.eval()
    print(f"testset: {len(testset)} positions (split={args.split if not args.smoke else 'smoke'})")

    rows = run_experiment(testset, td_net, device, az_net, device, td_depths, az_sims_list, minimax_depths, seed=args.seed)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_csv}")

    if not args.smoke:
        plot(rows, Path(args.out_fig))


if __name__ == "__main__":
    main()
