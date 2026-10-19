"""M7 Bolum 5: report tables (reports/tables/, both .md and .csv).

Builds:
  - master.{md,csv}: one row per final-tournament participant (OMR, per-
    phase OMR, total errors, vs_solver P1 W/D/L, corrected Elo [CI],
    ms/move, training games/wall-clock).
  - search_scaling.{md,csv}: reformatted runs/m6/search_scaling.csv.
  - threat_phase.{md,csv}: reformatted runs/m7/threat_phase_crosstab.csv.
  - case_study.{md,csv}: value/outcome correlation (az_run1_long first &
    last checkpoint, az_run2_long last checkpoint, td_cnn_run1).
  - error_types.{md,csv}: runs/m6/errors_<agent>_by_type.csv, combined.
  - opening_hypothesis.{md,csv}: reformatted runs/m7/opening_hypothesis.csv.

Reads only already-produced M6/M7 outputs (per-position caches, tournament
CSVs, metrics.csv) plus one cheap offline recomputation (td_cnn_run1's
value/outcome correlation, which its metrics.csv never logged -- a single
forward pass, no search, no retraining).

Usage:
    python scripts/make_tables.py
    python scripts/make_tables.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.az.train import value_outcome_correlation  # noqa: E402
from c4.agents.td_agent import default_device  # noqa: E402
from c4.agents.td_net import build_net  # noqa: E402
from c4.agents.td_net import evaluate_boards as td_evaluate_boards  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.checkpoints import checkpoint_elapsed_seconds, checkpoint_games, list_checkpoints  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from scripts.analyze_per_position import build_labels, load_cache  # noqa: E402

TABLES_DIR = Path("reports/tables")
PHASES = ("opening", "midgame", "endgame")

# (name, training_run_dir_or_None, cache_name)
MASTER_AGENTS = [
    ("random", None, "random"),
    ("heuristic", None, "heuristic"),
    ("minimax2", None, "minimax2"),
    ("minimax4", None, "minimax4"),
    ("minimax6", None, "minimax6"),
    ("td_linear", "runs/td_linear_run1", "td_linear"),
    ("td_cnn_d1", "runs/td_cnn_run1", "td_cnn_d1"),
    ("td_cnn_d3", "runs/td_cnn_run1", "td_cnn_d3"),
    ("az_s50", "runs/az_run2_long", "az_s50"),
    ("az_s200", "runs/az_run2_long", "az_s200"),
    ("az@82dk", "runs/az_run2_long", "az@82dk_s50"),  # earlier checkpoint -- see az82dk_games below
]


def write_table(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{name}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_path = TABLES_DIR / f"{name}.md"
    lines = ["| " + " | ".join(fieldnames) + " |", "|" + "|".join(["---"] * len(fieldnames)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(f)) for f in fieldnames) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {csv_path}, {md_path}")


def _fmt(v) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def load_ms_per_move_table(
    search_scaling_csv: Path = Path("runs/m6/search_scaling.csv"),
    extra_csv: Path = Path("runs/m7/ms_per_move_gpu_idle_extra.csv"),
) -> dict[str, dict]:
    """{agent: {"ms_per_move": float, "source": str}}. Primary source is
    exp_search_scaling.py's own per-config timings (taken with the GPU
    idle -- az_run2_long's training had already finished by the time
    search_scaling ran in run_m6.ps1's cheap-to-expensive order). The 4
    master-table agents it doesn't cover (random, heuristic, td_linear,
    az@82dk) are filled from a small supplementary GPU-idle timing pass
    (scripts/exp_final_tournament.py's measure_ms_per_move probe, run
    standalone -- see runs/m7/ms_per_move_gpu_idle_extra.csv)."""
    ms: dict[str, dict] = {}
    name_by_param = {
        ("td_cnn_alphabeta", "1"): "td_cnn_d1",
        ("td_cnn_alphabeta", "3"): "td_cnn_d3",
        ("az_mcts", "50"): "az_s50",
        ("az_mcts", "200"): "az_s200",
        ("minimax", "2"): "minimax2",
        ("minimax", "4"): "minimax4",
        ("minimax", "6"): "minimax6",
    }
    if search_scaling_csv.exists():
        for row in csv.DictReader(search_scaling_csv.open(encoding="utf-8")):
            agent = name_by_param.get((row["family"], row["param"]))
            if agent:
                ms[agent] = {"ms_per_move": float(row["ms_per_move"]), "source": "exp_search_scaling.py (GPU bos)"}
    if extra_csv.exists():
        for row in csv.DictReader(extra_csv.open(encoding="utf-8")):
            ms[row["agent"]] = {"ms_per_move": float(row["ms_per_move"]), "source": "GPU bos, ayri olcum (M7)"}
    return ms


def training_stats(run_dir: Optional[str], at_games: Optional[int] = None) -> tuple[Optional[int], Optional[float]]:
    """(games_played, wall_clock_minutes) -- the run's last row, or the row
    matching ``at_games`` if given (e.g. az@82dk uses an earlier
    checkpoint than az_run2_long's final one). Wall clock is always from
    checkpoint_elapsed_seconds (filesystem mtimes) -- the single
    consistent source used everywhere in this report (see that function's
    docstring for why the in-code elapsed_s/elapsed_total_s metrics.csv
    columns undercount and can't be used interchangeably across runs)."""
    if run_dir is None:
        return (None, None)
    with (Path(run_dir) / "metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = rows[-1] if at_games is None else next((r for r in rows if int(r["games_played"]) == at_games), rows[-1])
    games = int(row["games_played"])
    minutes = checkpoint_elapsed_seconds(run_dir)[games] / 60.0
    return (games, minutes)


def build_master_table(cache_dir: Path, labels: dict, vs_solver_csv: Path, elo_csv: Path, ms_per_move: dict[str, dict], az82dk_games: int) -> list[dict]:
    vs_solver = {row["agent"]: row for row in csv.DictReader(vs_solver_csv.open(encoding="utf-8"))}
    elo = {row["agent"]: row for row in csv.DictReader(elo_csv.open(encoding="utf-8"))}

    rows = []
    for name, run_dir, cache_name in MASTER_AGENTS:
        cache = load_cache(cache_dir / f"per_position_{cache_name}.csv")
        weak_hits = weak_n = strong_hits = strong_n = 0
        by_phase_hits = {p: 0 for p in PHASES}
        by_phase_n = {p: 0 for p in PHASES}
        for moves, row in cache.items():
            lbl = labels[moves]
            n_legal, n_best = int(row["n_legal"]), int(row["n_best"])
            hit = int(row["omr_weak"])
            if not lbl["trivial_weak"]:
                weak_hits += hit
                weak_n += 1
                by_phase_hits[lbl["phase"]] += hit
                by_phase_n[lbl["phase"]] += 1
            if n_best != n_legal:
                strong_hits += int(row["omr_strong"])
                strong_n += 1

        vs = vs_solver.get(name, {})
        e = elo.get(name, {})
        at_games = az82dk_games if name == "az@82dk" else None
        games, minutes = training_stats(run_dir, at_games=at_games)
        ms_entry = ms_per_move.get(name, {})
        ms_source = ms_entry.get("source")
        if ms_source and name.startswith("az"):
            ms_source += " [batch'siz]"

        rows.append(
            {
                "agent": name,
                "omr_weak_nontrivial": weak_hits / weak_n if weak_n else None,
                "omr_strong_nontrivial": strong_hits / strong_n if strong_n else None,
                "omr_weak_opening": by_phase_hits["opening"] / by_phase_n["opening"] if by_phase_n["opening"] else None,
                "omr_weak_midgame": by_phase_hits["midgame"] / by_phase_n["midgame"] if by_phase_n["midgame"] else None,
                "omr_weak_endgame": by_phase_hits["endgame"] / by_phase_n["endgame"] if by_phase_n["endgame"] else None,
                "total_errors": weak_n - weak_hits,
                "vs_solver_p1_w": vs.get("win"),
                "vs_solver_p1_d": vs.get("draw"),
                "vs_solver_p1_l": vs.get("loss"),
                "elo": float(e["elo"]) if e.get("elo") else None,
                "elo_ci_lo": float(e["ci_lo"]) if e.get("ci_lo") else None,
                "elo_ci_hi": float(e["ci_hi"]) if e.get("ci_hi") else None,
                "ms_per_move": ms_entry.get("ms_per_move"),
                "ms_per_move_source": ms_source,
                "training_games": games,
                "training_wallclock_min": minutes,
            }
        )
    return rows


def build_search_scaling_table(in_csv: Path) -> list[dict]:
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    for r in rows:
        r["omr_weak_nontrivial"] = float(r["omr_weak_nontrivial"])
        r["omr_strong_nontrivial"] = float(r["omr_strong_nontrivial"])
        r["ms_per_move"] = float(r["ms_per_move"])
    return rows


def build_threat_phase_table(in_csv: Path) -> list[dict]:
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    for r in rows:
        r["omr_weak_nontrivial"] = float(r["omr_weak_nontrivial"]) if r["omr_weak_nontrivial"] else None
        r["ci_lo"] = float(r["ci_lo"]) if r["ci_lo"] else None
        r["ci_hi"] = float(r["ci_hi"]) if r["ci_hi"] else None
    return rows


def build_case_study_table(testset: list[dict], device, smoke: bool) -> list[dict]:
    rows = []

    az1_ckpts = list_checkpoints("runs/az_run1_long")
    az2_ckpts = list_checkpoints("runs/az_run2_long")
    for label, ckpt_path in (
        ("az_run1_long (hatali, ilk ckpt)", az1_ckpts[0]),
        ("az_run1_long (hatali, son ckpt)", az1_ckpts[-1]),
        ("az_run2_long (duzeltilmis, son ckpt)", az2_ckpts[-1]),
    ):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        net = AZNet(channels=cfg.get("channels", 64), res_blocks=cfg.get("res_blocks", 5)).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        corr = value_outcome_correlation(net, device, testset)
        rows.append({"model": label, "games_played": checkpoint_games(ckpt_path), "value_outcome_corr": corr})

    td_ckpt_path = list_checkpoints("runs/td_cnn_run1")[-1]
    td_ckpt = torch.load(td_ckpt_path, map_location=device, weights_only=False)
    td_net = build_net(td_ckpt["arch"]).to(device)
    td_net.load_state_dict(td_ckpt["model_state"])
    td_net.eval()
    boards = [Board.from_moves(r["moves"]) for r in testset]
    outcomes = np.array([float(r["outcome"]) for r in testset])
    values = td_evaluate_boards(td_net, boards, device).detach().cpu().numpy()
    td_corr = float(np.corrcoef(values, outcomes)[0, 1]) if values.std() > 0 and outcomes.std() > 0 else None
    rows.append({"model": "td_cnn_run1 (son ckpt)", "games_played": checkpoint_games(td_ckpt_path), "value_outcome_corr": td_corr})
    return rows


FAMILY_OF = {
    "az_s200": "AZ", "az_s50": "AZ", "az@82dk": "AZ",
    "td_cnn_d3": "TD", "td_cnn_d1": "TD", "td_linear": "TD",
    "minimax6": "minimax", "minimax4": "minimax", "minimax2": "minimax",
    "heuristic": "baseline", "random": "baseline",
}
FAMILY_ORDER = ["AZ", "TD", "minimax", "baseline"]


def build_master_compact_table(master_rows: list[dict]) -> list[dict]:
    by_name = {r["agent"]: r for r in master_rows}
    ordered = sorted(
        by_name,
        key=lambda n: (FAMILY_ORDER.index(FAMILY_OF.get(n, "baseline")), -(by_name[n]["elo"] or 0.0)),
    )
    rows = []
    for name in ordered:
        r = by_name[name]
        elo_ci = f"{r['elo']:.0f} [{r['elo_ci_lo']:.0f}, {r['elo_ci_hi']:.0f}]" if r["elo"] is not None and r["elo_ci_lo"] is not None else _fmt(r["elo"])
        rows.append(
            {
                "aile": FAMILY_OF.get(name, "baseline"),
                "agent": name,
                "omr_weak_nontrivial": r["omr_weak_nontrivial"],
                "omr_weak_opening": r["omr_weak_opening"],
                "omr_weak_midgame": r["omr_weak_midgame"],
                "omr_weak_endgame": r["omr_weak_endgame"],
                "vs_solver_p1": f"{_fmt(r['vs_solver_p1_w'])}/{_fmt(r['vs_solver_p1_d'])}/{_fmt(r['vs_solver_p1_l'])}",
                "elo_ci": elo_ci,
                "ms_per_move": r["ms_per_move"],
            }
        )
    return rows


def build_error_types_table(agents: list[str], src_dir: Path) -> list[dict]:
    rows = []
    for agent in agents:
        path = src_dir / f"errors_{agent}_by_type.csv"
        if not path.exists():
            continue
        for row in csv.DictReader(path.open(encoding="utf-8")):
            row["agent"] = agent
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="M7: report tables")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--cache-dir", type=str, default="runs/m7")
    args = parser.parse_args()

    device = default_device()
    cache_dir = Path(args.cache_dir)

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
    else:
        testset = load_split(args.testset, split=args.split)
    labels = build_labels(testset)
    print(f"testset: {len(testset)} positions")

    if not args.smoke:
        ms_per_move = load_ms_per_move_table()
        master_rows = build_master_table(
            cache_dir,
            labels,
            Path("runs/m6/tournament/vs_solver.csv"),
            Path("runs/m7/elo_corrected.csv"),
            ms_per_move,
            az82dk_games=28160,
        )
        write_table(
            "master",
            ["agent", "omr_weak_nontrivial", "omr_strong_nontrivial", "omr_weak_opening", "omr_weak_midgame",
             "omr_weak_endgame", "total_errors", "vs_solver_p1_w", "vs_solver_p1_d", "vs_solver_p1_l",
             "elo", "elo_ci_lo", "elo_ci_hi", "ms_per_move", "ms_per_move_source", "training_games",
             "training_wallclock_min"],
            master_rows,
        )

        write_table(
            "master_compact",
            ["aile", "agent", "omr_weak_nontrivial", "omr_weak_opening", "omr_weak_midgame", "omr_weak_endgame",
             "vs_solver_p1", "elo_ci", "ms_per_move"],
            build_master_compact_table(master_rows),
        )

        write_table(
            "search_scaling",
            ["family", "param", "n", "omr_weak_nontrivial", "omr_strong_nontrivial", "ms_per_move"],
            build_search_scaling_table(Path("runs/m6/search_scaling.csv")),
        )

        write_table(
            "threat_phase",
            ["agent", "group", "phase", "n", "omr_weak_nontrivial", "ci_lo", "ci_hi"],
            build_threat_phase_table(Path("runs/m7/threat_phase_crosstab.csv")),
        )

        write_table(
            "error_types",
            ["agent", "phase", "error_type", "count", "phase_total", "rate"],
            build_error_types_table(["td_cnn", "td_linear", "az", "minimax6"], Path("runs/m6")),
        )

        if Path("runs/m7/opening_hypothesis.csv").exists():
            write_table(
                "opening_hypothesis",
                ["group", "td_score_pct", "n_games"],
                list(csv.DictReader(Path("runs/m7/opening_hypothesis.csv").open(encoding="utf-8"))),
            )

    write_table(
        "case_study",
        ["model", "games_played", "value_outcome_corr"],
        build_case_study_table(testset, device, args.smoke),
    )


if __name__ == "__main__":
    main()
