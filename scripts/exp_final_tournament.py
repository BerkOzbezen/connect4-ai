"""M6 Bolum 6: final round-robin tournament + Elo + vs-solver.

Participants (non-smoke): random, heuristic, minimax2/4/6, td_linear,
td_cnn (depth 1 and 3), az_run2_long (sims 50 and 200), "az@82dk" (the
az_run2_long checkpoint whose wall-clock training time is closest to
td_cnn_run1's total training time, sims 50). Every pair plays the same 30
shared 3-4 move random openings, each opening twice with colors swapped
(60 games/matchup). Elo is fit by max-likelihood (c4.eval.elo.compute_elo)
with 1000-resample bootstrap 95% CIs. Each agent also plays 50 games as
player 1 from the empty board against the solver.

Also reports a case-study row: az_run1_long (trained with the compute_z
sign bug) -- its final-split OMR and value/outcome correlation, for the
report's bug postmortem table.

Estimated full run time: several HOURS. 12 participants -> 66 matchups x
60 games = 3960 games, some with deep minimax/CNN search and two of them
needing a live solver subprocess; plus 2x50 vs-solver games per agent and
1000 Elo refits for bootstrap CIs. Run via scripts/run_m6.ps1 in a separate
window, not from an interactive session.

Usage:
    python scripts/exp_final_tournament.py
    python scripts/exp_final_tournament.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from c4.agents.az.agent import AZAgent  # noqa: E402
from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.az.train import value_outcome_correlation  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.board import WIDTH  # noqa: E402
from c4.eval.checkpoints import (  # noqa: E402
    checkpoint_at_elapsed,
    elapsed_seconds_via_mtime,
    latest_checkpoint,
)
from c4.eval.elo import compute_elo  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.tournament import GameResult, play_game, tally_results  # noqa: E402
from c4.solver import Solver  # noqa: E402


def build_participants(seed: int, device, smoke: bool) -> dict:
    agents = {
        "random": RandomAgent(seed=seed, name="random"),
        "heuristic": HeuristicAgent(seed=seed, name="heuristic"),
        "minimax2": MinimaxAgent(depth=2, seed=seed, name="minimax2"),
        "minimax4": MinimaxAgent(depth=4, seed=seed, name="minimax4"),
    }
    if smoke:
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
    agents["az_s50"] = AZAgent.from_checkpoint(
        latest_checkpoint("runs/az_run2_long"), sims=50, device=device, seed=seed, name="az_s50"
    )
    agents["az_s200"] = AZAgent.from_checkpoint(
        latest_checkpoint("runs/az_run2_long"), sims=200, device=device, seed=seed, name="az_s200"
    )

    target_elapsed = elapsed_seconds_via_mtime("runs/td_cnn_run1")
    az82_ckpt = checkpoint_at_elapsed("runs/az_run2_long", target_elapsed)
    agents["az@82dk"] = AZAgent.from_checkpoint(az82_ckpt, sims=50, device=device, seed=seed, name="az@82dk")
    return agents


def generate_openings(n: int, seed: int) -> list[list[int]]:
    """``n`` shared 3-4 move random openings, reused across every matchup
    so that all pairs are compared on identical starting positions."""
    rng = random.Random(seed)
    return [[rng.randrange(WIDTH) for _ in range(rng.choice([3, 4]))] for _ in range(n)]


def play_match_fixed_openings(agent1, agent2, openings: list[list[int]]) -> list[GameResult]:
    """Each opening played twice, colors swapped -> 2 * len(openings) games."""
    results = []
    for opening in openings:
        results.append(play_game(agent1, agent2, opening))
        results.append(play_game(agent2, agent1, opening))
    return results


def bootstrap_elo_ci(
    results: list[GameResult], anchor: str, n_bootstrap: int, epochs: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Resample games with replacement ``n_bootstrap`` times, refit Elo each
    time, and report the 2.5/97.5 percentile band per agent."""
    rng = random.Random(seed)
    n = len(results)
    names = {r.first_player for r in results} | {r.second_player for r in results}
    samples: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_bootstrap):
        resample = [results[rng.randrange(n)] for _ in range(n)]
        elo = compute_elo(resample, anchor=anchor, epochs=epochs)
        for name in names:
            samples[name].append(elo.get(name, 0.0))
    ci = {}
    for name, vals in samples.items():
        vals.sort()
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        ci[name] = (lo, hi)
    return ci


def run_vs_solver(agents: dict, n_games: int, seed: int, out_csv: Path) -> None:
    rows = []
    with Solver() as solver:
        solver_agent = SolverAgent(solver, seed=seed, name="solver_oracle")
        for name, agent in agents.items():
            t0 = time.perf_counter()
            win = draw = loss = 0
            for _ in range(n_games):
                r = play_game(agent, solver_agent)  # agent is seat 1
                if r.winner_seat is None:
                    draw += 1
                elif r.winner_seat == 1:
                    win += 1
                else:
                    loss += 1
            rows.append({"agent": name, "win": win, "draw": draw, "loss": loss})
            print(f"{name} vs solver (as P1, n={n_games}): {win}/{draw}/{loss} [{time.perf_counter() - t0:.1f}s]")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "win", "draw", "loss"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_csv}")


def run_az_run1_long_case_study(testset: list[dict], device, seed: int, out_csv: Path) -> None:
    """az_run1_long was trained with the compute_z sign bug (fixed in M5).
    Report its final-split OMR and value/outcome correlation as a
    postmortem row -- expected to show a noticeably *negative* correlation
    and below-par OMR relative to az_run2_long."""
    try:
        ckpt_path = latest_checkpoint("runs/az_run1_long")
    except FileNotFoundError:
        print("note: runs/az_run1_long not found, skipping buggy-run case study")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    net = AZNet(channels=cfg.get("channels", 64), res_blocks=cfg.get("res_blocks", 5)).to(device)
    net.load_state_dict(ckpt["model_state"])

    agent = AZAgent(net, device=device, sims=50, seed=seed, name="az_run1_long(buggy)")
    omr = evaluate_omr(agent, testset)
    corr = value_outcome_correlation(net, device, testset)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["checkpoint", "n", "omr_weak_nontrivial", "omr_strong_nontrivial", "value_outcome_corr"])
        writer.writerow([str(ckpt_path), omr["n"], omr["omr_weak_nontrivial"], omr["omr_strong_nontrivial"], corr])
    print(
        f"case study az_run1_long (buggy, {ckpt_path.name}): "
        f"omr_weak_nt={omr['omr_weak_nontrivial']}, corr={corr}"
    )
    print(f"saved: {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: final round-robin tournament")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--n-openings", type=int, default=30)
    parser.add_argument("--n-vs-solver", type=int, default=50)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--elo-epochs", type=int, default=500)
    parser.add_argument("--out-dir", type=str, default="runs/m6")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        n_openings, n_vs_solver, n_bootstrap, elo_epochs = 3, 2, 20, 50
    else:
        n_openings, n_vs_solver, n_bootstrap, elo_epochs = (
            args.n_openings,
            args.n_vs_solver,
            args.n_bootstrap,
            args.elo_epochs,
        )

    agents = build_participants(args.seed, device, args.smoke)
    print(f"participants ({len(agents)}): {list(agents.keys())}")

    openings = generate_openings(n_openings, seed=args.seed)
    print(f"openings: {len(openings)} shared openings, {2 * len(openings)} games/matchup")

    all_results: list[GameResult] = []
    match_rows = []
    for a_name, b_name in itertools.combinations(agents.keys(), 2):
        t0 = time.perf_counter()
        results = play_match_fixed_openings(agents[a_name], agents[b_name], openings)
        all_results.extend(results)
        w, d, l = tally_results(results, agents[a_name].name)
        print(f"{a_name} vs {b_name}: {w}-{d}-{l} [{time.perf_counter() - t0:.1f}s]")
        for r in results:
            match_rows.append(
                {
                    "first": r.first_player,
                    "second": r.second_player,
                    "winner": r.winner or "",
                    "num_moves": r.num_moves,
                    "opening": " ".join(map(str, r.opening)),
                }
            )

    with (out_dir / "final_tournament_matches.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["first", "second", "winner", "num_moves", "opening"])
        writer.writeheader()
        writer.writerows(match_rows)
    print(f"saved: {out_dir}/final_tournament_matches.csv ({len(match_rows)} games)")

    elo_point = compute_elo(all_results, anchor="random", epochs=elo_epochs)
    print(f"fitting Elo bootstrap CIs ({n_bootstrap} resamples)...")
    ci = bootstrap_elo_ci(all_results, "random", n_bootstrap, elo_epochs, args.seed)

    with (out_dir / "final_tournament_elo.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "elo", "ci_lo", "ci_hi"])
        for name, rating in sorted(elo_point.items(), key=lambda kv: -kv[1]):
            lo, hi = ci.get(name, (None, None))
            writer.writerow([name, rating, lo, hi])
            print(f"  {name:12s} elo={rating:8.1f}  [{lo:7.1f}, {hi:7.1f}]" if lo is not None else f"  {name}: {rating}")
    print(f"saved: {out_dir}/final_tournament_elo.csv")

    run_vs_solver(agents, n_vs_solver, args.seed, out_dir / "final_tournament_vs_solver.csv")

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
    else:
        testset = load_split(args.testset, split=args.split)
    run_az_run1_long_case_study(testset, device, args.seed, out_dir / "case_study_az_run1_long.csv")


if __name__ == "__main__":
    main()
