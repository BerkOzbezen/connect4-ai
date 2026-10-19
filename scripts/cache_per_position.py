"""M7 Bolum 2: per-position agent-choice cache for the final split.

For each of the 4000 final-split positions, records the agent's chosen
column and its OMR-weak/strong correctness, for every agent in AGENTS, to
runs/m7/per_position_<agent>.csv. BOLUM 3's threat/phase cross-tabs and
the master table's per-agent error counts are all derived from these
caches instead of re-running every agent again.

AZ agents (az_s0, az_s50, az@82dk_s50) use BATCHED multi-tree MCTS
(c4.agents.az.mcts.run_mcts over a chunk of many boards at once -- the
same machinery self-play training uses) instead of evaluating one
position at a time. One-at-a-time MCTS at sims=50 measured ~250 ms/move
during M6 (itself inflated by az_run2_long sharing the GPU) -- at that
rate 4000 positions alone would take ~15+ minutes per AZ agent; batching
amortizes the network forward pass across many boards per simulation
round and cuts this dramatically (see the printed speedup at the end of
--smoke or a real run).

Usage:
    python scripts/cache_per_position.py
    python scripts/cache_per_position.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from c4.agents.az.mcts import run_mcts  # noqa: E402
from c4.agents.az.net import AZNet, evaluate_boards, make_evaluator  # noqa: E402
from c4.agents.base import Agent  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.checkpoints import checkpoint_at_elapsed, elapsed_seconds_via_mtime, latest_checkpoint  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402

FIELDS = ["moves", "phase", "n_legal", "n_best", "move", "omr_weak", "omr_strong"]


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def batched_az_select_moves(
    net: AZNet, device: torch.device, boards: list[Board], sims: int, c_puct: float, seed: int, chunk_size: int = 128
) -> list[int]:
    """Chosen column per board, via run_mcts's batched multi-tree search
    over chunks of ``chunk_size`` boards at a time (sims=0: raw masked
    policy argmax, no tree). One shared rng advanced in board order, so
    chunk_size is purely a batching/performance knob -- see
    tests/test_cache_per_position.py for the chunk-size-invariance check
    this relies on."""
    evaluator = make_evaluator(net, device)
    rng = random.Random(seed)
    moves: list[int] = []
    for start in range(0, len(boards), chunk_size):
        chunk = boards[start : start + chunk_size]
        if sims == 0:
            policy, _ = evaluate_boards(net, chunk, device)
            policy = policy.cpu().tolist()
            for board, probs in zip(chunk, policy):
                legal = board.legal_moves()
                best = max(probs[c] for c in legal)
                best_cols = [c for c in legal if probs[c] == best]
                moves.append(rng.choice(best_cols))
        else:
            roots = run_mcts(evaluator, chunk, sims=sims, c_puct=c_puct)
            for root in roots:
                best = max(child.N for child in root.children.values())
                best_cols = [a for a, child in root.children.items() if child.N == best]
                moves.append(rng.choice(best_cols))
    return moves


class _PrecomputedMovesAgent(Agent):
    """Wraps a move-per-position list (from batched AZ search) as an
    Agent, purely so the rest of this script can treat every agent --
    AZ included -- through the same select_move-based cache loop."""

    def __init__(self, boards: list[Board], moves: list[int], name: str) -> None:
        self._lookup = {b.key(): m for b, m in zip(boards, moves)}
        self.name = name

    def select_move(self, board: Board) -> int:
        return self._lookup[board.key()]


def build_agents(seed: int, device, smoke: bool, testset: list[dict]) -> dict[str, Agent]:
    boards = [Board.from_moves(r["moves"]) for r in testset]
    agents: dict[str, Agent] = {
        "heuristic": HeuristicAgent(seed=seed, name="heuristic"),
        "minimax2": MinimaxAgent(depth=2, seed=seed, name="minimax2"),
    }
    if smoke:
        az_net = AZNet(channels=16, res_blocks=2).to(device)
        az_net.eval()
        moves = batched_az_select_moves(az_net, device, boards, sims=5, c_puct=2.0, seed=seed, chunk_size=8)
        agents["az_s5"] = _PrecomputedMovesAgent(boards, moves, "az_s5")
        return agents

    agents["minimax6"] = MinimaxAgent(depth=6, seed=seed, name="minimax6")
    agents["td_linear"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_linear_run1"), depth=1, device=device, seed=seed, name="td_linear"
    )
    agents["td_cnn_d1"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_cnn_run1"), depth=1, device=device, seed=seed, name="td_cnn_d1"
    )
    agents["td_cnn_d3"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_cnn_run1"), depth=3, device=device, seed=seed, name="td_cnn_d3"
    )

    az_ckpt_path = latest_checkpoint("runs/az_run2_long")
    az_ckpt = torch.load(az_ckpt_path, map_location=device, weights_only=False)
    az_cfg = az_ckpt.get("config", {})
    az_net = AZNet(channels=az_cfg.get("channels", 64), res_blocks=az_cfg.get("res_blocks", 5)).to(device)
    az_net.load_state_dict(az_ckpt["model_state"])
    az_net.eval()
    c_puct = az_cfg.get("c_puct", 2.0)

    target_elapsed = elapsed_seconds_via_mtime("runs/td_cnn_run1")
    az82_ckpt_path = checkpoint_at_elapsed("runs/az_run2_long", target_elapsed)
    az82_ckpt = torch.load(az82_ckpt_path, map_location=device, weights_only=False)
    az82_net = AZNet(channels=az_cfg.get("channels", 64), res_blocks=az_cfg.get("res_blocks", 5)).to(device)
    az82_net.load_state_dict(az82_ckpt["model_state"])
    az82_net.eval()

    for name, net, sims in (("az_s0", az_net, 0), ("az_s50", az_net, 50), ("az@82dk_s50", az82_net, 50)):
        t0 = time.perf_counter()
        moves = batched_az_select_moves(net, device, boards, sims=sims, c_puct=c_puct, seed=seed)
        dt = time.perf_counter() - t0
        print(f"{name}: batched search over {len(boards)} positions done [{dt:.1f}s, {1000 * dt / len(boards):.2f} ms/pos]")
        agents[name] = _PrecomputedMovesAgent(boards, moves, name)

    return agents


def cache_agent(agent: Agent, testset: list[dict], out_csv: Path) -> int:
    rows = []
    errors = 0
    for rec in testset:
        board = Board.from_moves(rec["moves"])
        scores: list[Optional[int]] = rec["scores"]
        legal_scores = [s for s in scores if s is not None]
        max_score = max(legal_scores)
        true_sign = _sign(max_score)

        move = agent.select_move(board)
        chosen_score = scores[move]
        omr_weak = _sign(chosen_score) == true_sign
        omr_strong = chosen_score == max_score
        errors += int(not omr_weak)
        rows.append(
            {
                "moves": rec["moves"],
                "phase": rec["phase"],
                "n_legal": rec["n_legal"],
                "n_best": rec["n_best"],
                "move": move,
                "omr_weak": int(omr_weak),
                "omr_strong": int(omr_strong),
            }
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="M7: per-position agent-choice cache")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--out-dir", type=str, default="runs/m7")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()
    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:40]
    else:
        testset = load_split(args.testset, split=args.split)
    print(f"testset: {len(testset)} positions (split={args.split if not args.smoke else 'smoke'})")

    t_start = time.perf_counter()
    agents = build_agents(args.seed, device, args.smoke, testset)
    print(f"participants: {list(agents.keys())}")

    out_dir = Path(args.out_dir)
    for name, agent in agents.items():
        t0 = time.perf_counter()
        errors = cache_agent(agent, testset, out_dir / f"per_position_{name}.csv")
        dt = time.perf_counter() - t0
        print(f"{name}: {errors}/{len(testset)} weak-OMR errors [{dt:.1f}s]")

    print(f"total [{time.perf_counter() - t_start:.1f}s]")


if __name__ == "__main__":
    main()
