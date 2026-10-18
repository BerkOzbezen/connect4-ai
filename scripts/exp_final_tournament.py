"""M6 Bolum 6: final round-robin tournament + Elo + vs-solver.

Participants (non-smoke): random, heuristic, minimax2/4/6, td_linear,
td_cnn (depth 1 and 3), az_run2_long (sims 50 and 200), "az@82dk" (the
az_run2_long checkpoint whose wall-clock training time is closest to
td_cnn_run1's total training time, sims 50). Every pair plays the same 30
shared 3-4 move random openings, each opening twice with colors swapped
(60 games/matchup). Elo is fit by Bradley-Terry MLE (c4.eval.elo, MM
fixed-point iteration) with 1000-resample bootstrap 95% CIs. Each agent
also plays 50 games as player 1 from the empty board against the solver.

Before playing anything, measures each participant's ms/move (quick
timing probe, not real games) and applies a decision rule to the
round-robin's estimated duration: if it's projected to exceed 4 hours,
drop --n-openings from 30 to 20; if that's still not enough, drop az_s200
from the round-robin only (it stays in vs_solver and in
exp_search_scaling.py, which isn't affected by this script at all). The
decision taken is logged to runs/m6/tournament/decision_log.txt. NOTE: if
az_run2_long is still training when this measurement runs, the GPU is
shared and az's ms/move readings (and therefore the duration estimate)
will be pessimistic -- real throughput once training finishes will be
higher, so the decision rule errs toward *not* cutting scope unnecessarily
only in the sense that an inflated estimate makes a cut more likely, not
less; this is called out explicitly in the decision log.

Both the round-robin and vs_solver phases write results to disk the
moment each matchup/agent finishes (runs/m6/tournament/matches.csv and
vs_solver.csv) and, by default (--resume), skip anything already recorded
there on a restart -- so an interrupted multi-hour run can be resumed by
just running the script again.

Also reports a case-study row: az_run1_long (trained with the compute_z
sign bug) -- its final-split OMR and value/outcome correlation, for the
report's bug postmortem table.

Estimated full run time: several HOURS (see the decision-rule docstring
above); exact estimate is printed and logged at the start of each run.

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
from c4.agents.base import Agent  # noqa: E402
from c4.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.random_agent import RandomAgent  # noqa: E402
from c4.agents.solver_agent import SolverAgent  # noqa: E402
from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.board import WIDTH, Board  # noqa: E402
from c4.eval.checkpoints import (  # noqa: E402
    checkpoint_at_elapsed,
    elapsed_seconds_via_mtime,
    latest_checkpoint,
)
from c4.eval.elo import aggregate_matchups, bootstrap_elo_ci, compute_elo_aggregated  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.tournament import GameResult, play_game, tally_results  # noqa: E402
from c4.solver import Solver  # noqa: E402

# td_cnn_run1's final self-play avg_game_length (metrics.csv) -- used only
# as a rough plies-per-game constant for the duration estimate, not as a
# measurement taken by this script.
AVG_GAME_LENGTH_PLIES = 33.0
MATCH_FIELDS = ["first", "second", "winner", "winner_seat", "num_moves", "opening"]
VS_SOLVER_FIELDS = ["agent", "win", "draw", "loss"]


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


def measure_ms_per_move(agent: Agent, n_samples: int = 15, seed: int = 0) -> float:
    """Average ms/move over ``n_samples`` positions reached by random
    rollouts of varying depth (a quick timing probe, not real games)."""
    rng = random.Random(seed)
    roller = RandomAgent(seed=seed)
    total = 0.0
    counted = 0
    while counted < n_samples:
        board = Board.empty()
        for _ in range(rng.randrange(2, 22)):
            if board.is_terminal():
                break
            board = board.play(roller.select_move(board))
        if board.is_terminal():
            continue
        t0 = time.perf_counter()
        agent.select_move(board)
        total += time.perf_counter() - t0
        counted += 1
    return 1000.0 * total / counted


def estimate_tournament_seconds(
    participant_ms: dict[str, float], n_openings: int, avg_game_length: float = AVG_GAME_LENGTH_PLIES
) -> float:
    """Rough wall-clock estimate for a full round robin among
    ``participant_ms``'s keys: every pair plays 2*n_openings games, each
    game ~avg_game_length plies split evenly between the two agents."""
    games_per_matchup = 2 * n_openings
    total = 0.0
    for a, b in itertools.combinations(participant_ms.keys(), 2):
        per_game_s = (avg_game_length / 2.0) * (participant_ms[a] + participant_ms[b]) / 1000.0
        total += games_per_matchup * per_game_s
    return total


def apply_tournament_decision_rule(
    agents: dict, n_openings: int, seed: int, log_lines: list[str], n_samples: int = 15
) -> tuple[dict, int]:
    """Measure ms/move for every participant, estimate the round-robin's
    duration, and mechanically shrink scope if it's projected over 4
    hours: first n_openings 30->20, then (if still over) drop az_s200 from
    the round robin (kept in vs_solver and in exp_search_scaling.py).
    Returns (tournament_agents, n_openings) -- ``agents`` itself (used for
    vs_solver/case-study) is left untouched."""
    participant_ms = {name: measure_ms_per_move(agent, n_samples=n_samples, seed=seed) for name, agent in agents.items()}
    log_lines.append("measured ms/move (GPU may be shared with az_run2_long training -> pessimistic):")
    for name, ms in sorted(participant_ms.items(), key=lambda kv: -kv[1]):
        log_lines.append(f"  {name:12s} {ms:8.2f} ms/move")

    tournament_agents = dict(agents)
    estimate_s = estimate_tournament_seconds(participant_ms, n_openings)
    log_lines.append(f"estimated round-robin duration at n_openings={n_openings}: {estimate_s / 3600.0:.2f} h")

    if estimate_s > 4 * 3600.0 and n_openings == 30:
        n_openings = 20
        estimate_s = estimate_tournament_seconds(participant_ms, n_openings)
        log_lines.append(
            f"KARAR: >4h, n_openings 30->20. Yeni tahmin: {estimate_s / 3600.0:.2f} h"
        )

    if estimate_s > 4 * 3600.0 and "az_s200" in tournament_agents:
        del tournament_agents["az_s200"]
        estimate_s = estimate_tournament_seconds(
            {k: v for k, v in participant_ms.items() if k in tournament_agents}, n_openings
        )
        log_lines.append(
            f"KARAR: hala >4h, az_s200 round-robin'den cikarildi (vs_solver/search_scaling'de kaliyor). "
            f"Yeni tahmin: {estimate_s / 3600.0:.2f} h"
        )

    log_lines.append(f"final: n_openings={n_openings}, {len(tournament_agents)} round-robin participants")
    return tournament_agents, n_openings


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


def _game_to_row(r: GameResult) -> dict:
    return {
        "first": r.first_player,
        "second": r.second_player,
        "winner": r.winner or "",
        "winner_seat": r.winner_seat if r.winner_seat is not None else "",
        "num_moves": r.num_moves,
        "opening": " ".join(map(str, r.opening)),
    }


def _row_to_game(row: dict) -> GameResult:
    opening = tuple(int(c) for c in row["opening"].split()) if row["opening"] else ()
    winner_seat = int(row["winner_seat"]) if row["winner_seat"] else None
    return GameResult(
        first_player=row["first"],
        second_player=row["second"],
        winner=row["winner"] or None,
        winner_seat=winner_seat,
        num_moves=int(row["num_moves"]),
        opening=opening,
    )


def load_completed_matchups(matches_csv: Path, names: set[str]) -> dict[frozenset, list[GameResult]]:
    if not matches_csv.exists():
        return {}
    completed: dict[frozenset, list[GameResult]] = {}
    with matches_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["first"] not in names or row["second"] not in names:
                continue
            key = frozenset((row["first"], row["second"]))
            completed.setdefault(key, []).append(_row_to_game(row))
    return completed


def append_matches(matches_csv: Path, results: list[GameResult]) -> None:
    matches_csv.parent.mkdir(parents=True, exist_ok=True)
    is_new = not matches_csv.exists()
    with matches_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MATCH_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerows(_game_to_row(r) for r in results)


def run_round_robin(
    tournament_agents: dict, openings: list[list[int]], matches_csv: Path, resume: bool
) -> list[GameResult]:
    expected_games = 2 * len(openings)
    pair_names = {name for name in tournament_agents}
    completed = load_completed_matchups(matches_csv, pair_names) if resume else {}

    matchups = list(itertools.combinations(tournament_agents.keys(), 2))
    total = len(matchups)
    all_results: list[GameResult] = []
    matchup_times: list[float] = []

    for i, (a_name, b_name) in enumerate(matchups, 1):
        key = frozenset((a_name, b_name))
        if key in completed and len(completed[key]) >= expected_games:
            all_results.extend(completed[key])
            print(f"[{i}/{total}] {a_name} vs {b_name}: ATLANDI (resume, {len(completed[key])} oyun mevcut)")
            continue

        t0 = time.perf_counter()
        results = play_match_fixed_openings(tournament_agents[a_name], tournament_agents[b_name], openings)
        dt = time.perf_counter() - t0
        all_results.extend(results)
        append_matches(matches_csv, results)
        matchup_times.append(dt)

        avg = sum(matchup_times) / len(matchup_times)
        eta_min = (total - i) * avg / 60.0
        w, d, l = tally_results(results, tournament_agents[a_name].name)
        print(f"[{i}/{total}] {a_name} vs {b_name}: {w}-{d}-{l} [{dt:.1f}s] (ETA: {eta_min:.1f} dk)")

    return all_results


def load_completed_vs_solver(path: Path, names: set[str]) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["agent"] in names:
                out[row["agent"]] = {"win": int(row["win"]), "draw": int(row["draw"]), "loss": int(row["loss"])}
    return out


def run_vs_solver(agents: dict, n_games: int, seed: int, out_csv: Path, resume: bool) -> None:
    completed = load_completed_vs_solver(out_csv, set(agents)) if resume else {}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists()

    total = len(agents)
    times: list[float] = []
    with Solver() as solver, out_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=VS_SOLVER_FIELDS)
        if not file_exists:
            writer.writeheader()
        solver_agent = SolverAgent(solver, seed=seed, name="solver_oracle")

        for i, (name, agent) in enumerate(agents.items(), 1):
            if name in completed:
                print(f"[{i}/{total}] {name} vs solver: ATLANDI (resume)")
                continue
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
            dt = time.perf_counter() - t0
            writer.writerow({"agent": name, "win": win, "draw": draw, "loss": loss})
            f.flush()
            times.append(dt)

            avg = sum(times) / len(times)
            eta_min = (total - i) * avg / 60.0
            print(f"[{i}/{total}] {name} vs solver (n={n_games}): {win}/{draw}/{loss} [{dt:.1f}s] (ETA: {eta_min:.1f} dk)")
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
    parser.add_argument("--elo-epochs", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default="runs/m6")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()
    out_dir = Path(args.out_dir)
    tournament_dir = out_dir / "tournament"
    tournament_dir.mkdir(parents=True, exist_ok=True)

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

    decision_log: list[str] = []
    tournament_agents, n_openings = apply_tournament_decision_rule(agents, n_openings, args.seed, decision_log)
    for line in decision_log:
        print(line)
    (tournament_dir / "decision_log.txt").write_text("\n".join(decision_log) + "\n", encoding="utf-8")

    openings = generate_openings(n_openings, seed=args.seed)
    print(f"openings: {len(openings)} shared openings, {2 * len(openings)} games/matchup")

    all_results = run_round_robin(tournament_agents, openings, tournament_dir / "matches.csv", args.resume)
    print(f"round robin: {len(all_results)} games total")

    aggregated = aggregate_matchups(all_results)
    elo_point = compute_elo_aggregated(aggregated, anchor="random", epochs=elo_epochs)
    print(f"fitting Elo bootstrap CIs ({n_bootstrap} resamples)...")
    t0 = time.perf_counter()
    ci = bootstrap_elo_ci(aggregated, "random", n_bootstrap, elo_epochs, args.seed)
    print(f"bootstrap done [{time.perf_counter() - t0:.1f}s]")

    with (out_dir / "final_tournament_elo.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "elo", "ci_lo", "ci_hi"])
        for name, rating in sorted(elo_point.items(), key=lambda kv: -kv[1]):
            lo, hi = ci.get(name, (None, None))
            writer.writerow([name, rating, lo, hi])
            print(f"  {name:12s} elo={rating:8.1f}  [{lo:7.1f}, {hi:7.1f}]" if lo is not None else f"  {name}: {rating}")
    print(f"saved: {out_dir}/final_tournament_elo.csv")

    run_vs_solver(agents, n_vs_solver, args.seed, tournament_dir / "vs_solver.csv", args.resume)

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
    else:
        testset = load_split(args.testset, split=args.split)
    run_az_run1_long_case_study(testset, device, args.seed, out_dir / "case_study_az_run1_long.csv")


if __name__ == "__main__":
    main()
