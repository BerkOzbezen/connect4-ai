"""M6 Bolum 5: error analysis for a single agent.

Breaks down the agent's weak-OMR errors on the "final" split by phase and
error type (win->draw, win->loss, draw->loss), and by how constrained the
position was (n_legal, n_best). Writes the 8 most instructive errors (one
per phase x error-type bucket where possible) to a markdown report with an
ASCII board, the solver's 7 column scores, the agent's choice, and the true
best move(s). Also plays the agent as first player against the solver and
histograms the ply of its first non-optimal move.

Estimated full run time: ~3-10 min depending on agent (dominated by the
vs-solver games, which need a live solver subprocess per move).

Usage:
    python scripts/exp_errors.py --agent td_cnn
    python scripts/exp_errors.py --agent td_cnn --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.board import WIDTH, Board  # noqa: E402
from c4.eval.checkpoints import latest_checkpoint  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.solver import Solver  # noqa: E402


def _sign(x) -> int:
    return (x > 0) - (x < 0)


def build_agent(kind: str, seed: int, device):
    if kind == "random":
        return RandomAgent(seed=seed, name="random")
    if kind == "heuristic":
        return HeuristicAgent(seed=seed, name="heuristic")
    if kind.startswith("minimax"):
        depth = int(kind.replace("minimax", ""))
        return MinimaxAgent(depth=depth, seed=seed, name=kind)
    if kind == "td_cnn":
        return TDAgent.from_checkpoint(latest_checkpoint("runs/td_cnn_run1"), depth=1, device=device, seed=seed, name="td_cnn")
    if kind == "td_linear":
        return TDAgent.from_checkpoint(latest_checkpoint("runs/td_linear_run1"), depth=1, device=device, seed=seed, name="td_linear")
    if kind == "az":
        return AZAgent.from_checkpoint(latest_checkpoint("runs/az_run2_long"), sims=50, device=device, seed=seed, name="az")
    raise ValueError(f"unknown --agent kind: {kind!r}")


def classify_error(rec: dict, move: int) -> tuple[int, int]:
    """(true_sign, chosen_sign); error_type derived by the caller."""
    legal_scores = [s for s in rec["scores"] if s is not None]
    true_sign = _sign(max(legal_scores))
    chosen_sign = _sign(rec["scores"][move])
    return true_sign, chosen_sign


def error_type(true_sign: int, chosen_sign: int) -> str:
    if true_sign == chosen_sign:
        return "none"
    if true_sign == 1 and chosen_sign == 0:
        return "win_to_draw"
    if true_sign == 1 and chosen_sign == -1:
        return "win_to_loss"
    if true_sign == 0 and chosen_sign == -1:
        return "draw_to_loss"
    return "other"


def bucket_n(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 2:
        return "2"
    if n <= 3:
        return "3"
    return "4+"


def render_board_md(board: Board) -> str:
    return "```\n" + str(board) + "\n```"


def pick_instructive_examples(errors: list[dict], k: int) -> list[dict]:
    by_bucket: dict[tuple, list[dict]] = defaultdict(list)
    for e in errors:
        by_bucket[(e["phase"], e["error_type"])].append(e)
    buckets = list(by_bucket.values())
    picked: list[dict] = []
    i = 0
    while len(picked) < k and buckets:
        bucket = buckets[i % len(buckets)]
        if bucket:
            picked.append(bucket.pop(0))
        buckets = [b for b in buckets if b]
        if not buckets:
            break
        i += 1
    return picked[:k]


def write_examples_md(path: Path, agent_name: str, examples: list[dict]) -> None:
    lines = [f"# En ogretici hatalar: {agent_name}\n"]
    for i, e in enumerate(examples, 1):
        rec = e["record"]
        board = e["board"]
        lines.append(f"## {i}. asama={rec['phase']} hata_turu={e['error_type']} hamle_sayisi={rec['num_moves']}\n")
        lines.append(render_board_md(board))
        lines.append("")
        lines.append(f"- moves: `{rec['moves']}`")
        lines.append(f"- solver skorlari (sutun 0-6): `{rec['scores']}`")
        lines.append(f"- ajanin secimi: sutun {e['move']} (skor={rec['scores'][e['move']]})")
        lines.append(f"- en iyi hamle(ler): {rec['best_moves']} (skor={max(s for s in rec['scores'] if s is not None)})")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def first_mistake_plies(agent, solver, n_games: int, seed: int) -> list[int]:
    """Play `agent` as player 1 against the solver `n_games` times (from
    the empty board); for each game, find the ply (1-based) of the agent's
    first weak-suboptimal move, or None if it played perfectly throughout."""
    import random

    from c4.agents.solver_agent import SolverAgent

    solver_agent = SolverAgent(solver, seed=seed)
    plies: list[Optional[int]] = []
    for g in range(n_games):
        board = Board.empty()
        ply = 0
        mistake_ply = None
        while not board.is_terminal():
            ply += 1
            if board.current_player == 1:
                scores = solver.analyze(board)
                legal_scores = [s for s in scores.values() if s is not None]
                true_sign = _sign(max(legal_scores))
                move = agent.select_move(board)
                if mistake_ply is None and _sign(scores[move]) != true_sign:
                    mistake_ply = ply
            else:
                move = solver_agent.select_move(board)
            board = board.play(move)
        plies.append(mistake_ply)
    return plies


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: single-agent error analysis")
    parser.add_argument("--agent", type=str, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--n-examples", type=int, default=8)
    parser.add_argument("--n-vs-solver", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="runs/m6")
    parser.add_argument("--out-md", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()
    agent = build_agent(args.agent, args.seed, device)

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:40]
        n_vs_solver = 2
    else:
        testset = load_split(args.testset, split=args.split)
        n_vs_solver = args.n_vs_solver
    print(f"testset: {len(testset)} positions, agent={agent.name}")

    errors = []
    by_type = Counter()
    by_phase_total = Counter()
    by_nlegal_total: dict[str, int] = Counter()
    by_nlegal_err: dict[str, int] = Counter()
    by_nbest_total: dict[str, int] = Counter()
    by_nbest_err: dict[str, int] = Counter()

    for rec in testset:
        board = Board.from_moves(rec["moves"])
        move = agent.select_move(board)
        true_sign, chosen_sign = classify_error(rec, move)
        etype = error_type(true_sign, chosen_sign)
        by_phase_total[rec["phase"]] += 1
        nl_b = bucket_n(rec["n_legal"])
        nb_b = bucket_n(rec["n_best"])
        by_nlegal_total[nl_b] += 1
        by_nbest_total[nb_b] += 1
        if etype != "none":
            by_type[(rec["phase"], etype)] += 1
            by_nlegal_err[nl_b] += 1
            by_nbest_err[nb_b] += 1
            errors.append({"record": rec, "board": board, "move": move, "error_type": etype, "phase": rec["phase"]})

    print(f"total errors: {len(errors)}/{len(testset)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / f"errors_{args.agent}_by_type.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "error_type", "count", "phase_total", "rate"])
        for phase in ("opening", "midgame", "endgame"):
            for etype in ("win_to_draw", "win_to_loss", "draw_to_loss"):
                c = by_type.get((phase, etype), 0)
                total = by_phase_total.get(phase, 0)
                w.writerow([phase, etype, c, total, c / total if total else None])

    with (out_dir / f"errors_{args.agent}_by_constraint.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "bucket", "n_total", "n_errors", "error_rate"])
        for b in ("1", "2", "3", "4+"):
            t = by_nlegal_total.get(b, 0)
            e = by_nlegal_err.get(b, 0)
            w.writerow(["n_legal", b, t, e, e / t if t else None])
        for b in ("1", "2", "3", "4+"):
            t = by_nbest_total.get(b, 0)
            e = by_nbest_err.get(b, 0)
            w.writerow(["n_best", b, t, e, e / t if t else None])
    print(f"saved: {out_dir}/errors_{args.agent}_by_type.csv, errors_{args.agent}_by_constraint.csv")

    examples = pick_instructive_examples(errors, args.n_examples)
    out_md = Path(args.out_md) if args.out_md else Path(f"reports/error_examples_{args.agent}.md")
    write_examples_md(out_md, agent.name, examples)
    print(f"saved: {out_md} ({len(examples)} examples)")

    with Solver() as solver:
        plies = first_mistake_plies(agent, solver, n_vs_solver, args.seed)
    dist = Counter(plies)
    print(f"\nfirst-mistake ply distribution over {n_vs_solver} vs-solver games (agent as player 1):")
    for ply in sorted((p for p in dist if p is not None)):
        print(f"  ply {ply:2d}: {dist[ply]}")
    print(f"  never mistaken: {dist[None]}")

    with (out_dir / f"errors_{args.agent}_first_mistake_ply.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "first_mistake_ply"])
        for i, p in enumerate(plies):
            w.writerow([i, p if p is not None else ""])
    print(f"saved: {out_dir}/errors_{args.agent}_first_mistake_ply.csv")


if __name__ == "__main__":
    main()
