"""M6: cross-experiment duration estimate.

Measures each participant's real ms/move (quick timing probe -- a handful
of select_move calls on sampled positions, NOT real games or a full
experiment run) and combines it with each M6 experiment's known structure
(final-split size, checkpoint counts, sims/depth lists, vs-solver game
counts) into a rough total-duration table for scripts/run_m6.ps1.

NOTE: if az_run2_long is still training when this runs, the GPU is shared
and every az_* timing (and any total that includes it) will be
pessimistic -- real throughput once training finishes will be higher. This
is a timing *estimate*, not one of the M6 experiments itself; it does not
touch az_run2_long's checkpoints beyond read-only inference.

Usage:
    python scripts/exp_timing_estimate.py
    python scripts/exp_timing_estimate.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.eval.checkpoints import latest_checkpoint  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from scripts.exp_final_tournament import (  # noqa: E402
    AVG_GAME_LENGTH_PLIES,
    apply_tournament_decision_rule,
    build_participants,
    estimate_tournament_seconds,
    measure_ms_per_move,
)

FIELDS = ["experiment", "seconds", "note"]


def build_timing_roster(seed: int, device, smoke: bool) -> dict:
    """random/heuristic/minimax2/4/6 + td_linear/td_cnn(d1) + az(s50) --
    enough distinct agent *speeds* to extrapolate every M6 experiment's
    configs from, without re-measuring every single depth/sims value."""
    roster = {
        "random": RandomAgent(seed=seed, name="random"),
        "heuristic": HeuristicAgent(seed=seed, name="heuristic"),
        "minimax2": MinimaxAgent(depth=2, seed=seed, name="minimax2"),
        "minimax4": MinimaxAgent(depth=4, seed=seed, name="minimax4"),
        "minimax6": MinimaxAgent(depth=6, seed=seed, name="minimax6"),
    }
    if smoke:
        return roster
    roster["td_linear_d1"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_linear_run1"), depth=1, device=device, seed=seed, name="td_linear_d1"
    )
    roster["td_cnn_d1"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_cnn_run1"), depth=1, device=device, seed=seed, name="td_cnn_d1"
    )
    roster["td_cnn_d3"] = TDAgent.from_checkpoint(
        latest_checkpoint("runs/td_cnn_run1"), depth=3, device=device, seed=seed, name="td_cnn_d3"
    )
    az_ckpt = latest_checkpoint("runs/az_run2_long")
    roster["az_s50"] = AZAgent.from_checkpoint(az_ckpt, sims=50, device=device, seed=seed, name="az_s50")
    roster["az_s200"] = AZAgent.from_checkpoint(az_ckpt, sims=200, device=device, seed=seed, name="az_s200")
    return roster


def estimate_search_scaling(ms: dict, final_n: int) -> float:
    # td depths 1-4: depth>1 costs roughly depth x the depth-1 ms/move
    # (negamax branching ~4 legal cols on average); az sims scale roughly
    # linearly with sims count above its sims=50 baseline; minimax depths
    # scale similarly off its depth=2 baseline.
    td_total = sum(final_n * ms["td_cnn_d1"] / 1000.0 * depth for depth in (1, 2, 3, 4))
    az_total = sum(final_n * (ms["az_s50"] / 50.0) * max(sims, 5) / 1000.0 for sims in (0, 25, 50, 100, 200, 400))
    minimax_total = sum(final_n * ms["minimax2"] / 1000.0 * (depth / 2.0) for depth in (2, 4, 6))
    return td_total + az_total + minimax_total


def estimate_td_linear_diag(ms: dict, final_n: int, n_checkpoints: int = 8) -> float:
    return n_checkpoints * final_n * (ms["td_linear_d1"] + ms["td_cnn_d1"]) / 1000.0


def estimate_threats(ms: dict, final_n: int) -> float:
    agents_ms = [ms["random"], ms["heuristic"], ms["minimax2"], ms["minimax6"], ms["td_cnn_d1"], ms["az_s50"]]
    # ~1.7x final_n per agent: GROUPS overlap (p1_any/p2_any double up with
    # their odd/even sub-groups), so evaluate_omr runs more than once per
    # position on average.
    return sum(1.7 * final_n * m / 1000.0 for m in agents_ms)


def estimate_errors(ms: dict, final_n: int, n_vs_solver: int = 20) -> float:
    agents_ms = {"td_cnn_d1": ms["td_cnn_d1"], "td_linear_d1": ms["td_linear_d1"], "az_s50": ms["az_s50"], "minimax6": ms["minimax6"]}
    total = 0.0
    for m in agents_ms.values():
        total += final_n * m / 1000.0  # error breakdown pass
        total += n_vs_solver * (AVG_GAME_LENGTH_PLIES / 2.0) * m / 1000.0  # vs-solver games
    return total


def estimate_final_tournament(agents: dict, seed: int) -> tuple[float, list[str]]:
    log: list[str] = []
    tournament_agents, n_openings = apply_tournament_decision_rule(agents, n_openings=30, seed=seed, log_lines=log)
    rr_seconds = estimate_tournament_seconds(
        {name: measure_ms_per_move(a, seed=seed) for name, a in tournament_agents.items()}, n_openings
    )
    vs_solver_ms = {name: measure_ms_per_move(a, seed=seed) for name, a in agents.items()}
    vs_solver_seconds = sum(50 * (AVG_GAME_LENGTH_PLIES / 2.0) * m / 1000.0 for m in vs_solver_ms.values())
    bootstrap_seconds = 5.0  # measured well under 1s for 1000 resamples; padded for the real 12-agent graph
    return rr_seconds + vs_solver_seconds + bootstrap_seconds, log


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: cross-experiment duration estimate")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--out-csv", type=str, default="runs/m6/timing_estimate.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()
    print("NOT: GPU su anda az_run2_long egitimiyle paylasimli olabilir -> olcumler kotumser olabilir.")

    roster = build_timing_roster(args.seed, device, args.smoke)
    ms = {name: measure_ms_per_move(agent, n_samples=5 if args.smoke else 15, seed=args.seed) for name, agent in roster.items()}
    print("measured ms/move:")
    for name, m in sorted(ms.items(), key=lambda kv: -kv[1]):
        print(f"  {name:14s} {m:8.2f} ms/move")

    final_n = 10 if args.smoke else len(load_split(args.testset, split="final"))
    print(f"final split size: {final_n}")

    rows: list[dict] = []
    if args.smoke:
        rows.append({"experiment": "exp_search_scaling", "seconds": final_n * ms["minimax2"] / 1000.0, "note": "smoke estimate"})
        total = rows[0]["seconds"]
    else:
        search_scaling_s = estimate_search_scaling(ms, final_n)
        td_linear_diag_s = estimate_td_linear_diag(ms, final_n)
        threats_s = estimate_threats(ms, final_n)
        errors_s = estimate_errors(ms, final_n)

        agents = build_participants(args.seed, device, smoke=False)
        tournament_s, decision_log = estimate_final_tournament(agents, args.seed)

        rows = [
            {"experiment": "exp_td_linear_diag", "seconds": td_linear_diag_s, "note": "8 checkpoint x 2 net"},
            {"experiment": "exp_threats", "seconds": threats_s, "note": "6 agent x 7 overlapping group"},
            {"experiment": "exp_errors (x4 agent)", "seconds": errors_s, "note": "final-set + 20 vs-solver games each"},
            {"experiment": "exp_search_scaling", "seconds": search_scaling_s, "note": "13 configs on final split"},
            {"experiment": "exp_final_tournament", "seconds": tournament_s, "note": "round-robin+vs_solver+bootstrap"},
        ]
        total = sum(r["seconds"] for r in rows)
        print("\nkarar kurali gunlugu (final turnuva):")
        for line in decision_log:
            print(f"  {line}")

    rows.append({"experiment": "TOTAL (run_m6.ps1)", "seconds": total, "note": "sirali calisirsa"})

    print("\ntahmini sureler (ucuzdan pahaliya calisma sirasiyla):")
    for r in rows:
        h = r["seconds"] / 3600.0
        print(f"  {r['experiment']:28s} {r['seconds']:10.0f} s  (~{h:5.2f} saat)  {r['note']}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved: {out_csv}")


if __name__ == "__main__":
    main()
