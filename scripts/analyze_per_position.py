"""M7 Bolum 3: threat x phase cross-tab, odd/even threat Wilson CIs, and
az@82dk's final-split OMR -- all derived from the BOLUM 2 per-position
caches (runs/m7/per_position_<agent>.csv), joined back against the
original solver-labeled testset to recover the full score list (needed
for the weak-OMR "nontrivial" filter and the threat/parity classification,
neither of which the cache stores directly).

The point of crossing threat-group with phase (rather than just the
threat-group table BOLUM 4 already has from M6's exp_threats.py) is to
separate two confounded effects: "no_threat" positions are disproportionately
*early* (few stones down -> no 3-in-a-rows yet), so a low OMR on
"no_threat" could just be the well-known "openings are hard" effect in
disguise. Looking within each phase separately checks whether threat
presence/parity still matters once phase is held fixed.

Usage:
    python scripts/analyze_per_position.py
    python scripts/analyze_per_position.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.board import Board  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from c4.eval.threats import classify_position  # noqa: E402

GROUPS = ["p1_odd", "p1_even", "p1_any", "p2_odd", "p2_even", "p2_any", "no_threat"]
PHASES = ("opening", "midgame", "endgame")
Z_95 = 1.959963984540054


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def wilson_ci(successes: int, n: int, z: float = Z_95) -> tuple[Optional[float], Optional[float]]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (None, None)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def two_proportion_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """(diff, ci_lo, ci_hi) for p1 - p2, normal-approximation CI (Wald)."""
    if n1 == 0 or n2 == 0:
        return (None, None, None)
    p1, p2 = k1 / n1, k2 / n2
    diff = p1 - p2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return (diff, diff - z * se, diff + z * se)


def load_cache(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {row["moves"]: row for row in csv.DictReader(f)}


def build_labels(testset: list[dict]) -> dict[str, dict]:
    labels = {}
    for rec in testset:
        board = Board.from_moves(rec["moves"])
        legal_scores = [s for s in rec["scores"] if s is not None]
        true_sign = _sign(max(legal_scores))
        trivial_weak = all(_sign(s) == true_sign for s in legal_scores)
        labels[rec["moves"]] = {
            "phase": rec["phase"],
            "trivial_weak": trivial_weak,
            "threat": classify_position(board),
        }
    return labels


def threat_phase_crosstab(cache: dict, labels: dict, agent_name: str) -> list[dict]:
    hits = defaultdict(int)
    totals = defaultdict(int)
    for moves, row in cache.items():
        lbl = labels[moves]
        if lbl["trivial_weak"]:
            continue
        hit = int(row["omr_weak"])
        for g in GROUPS:
            if lbl["threat"][g]:
                hits[(g, lbl["phase"])] += hit
                totals[(g, lbl["phase"])] += 1

    rows = []
    for g in GROUPS:
        for phase in PHASES:
            n = totals.get((g, phase), 0)
            k = hits.get((g, phase), 0)
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    "agent": agent_name,
                    "group": g,
                    "phase": phase,
                    "n": n,
                    "omr_weak_nontrivial": (k / n) if n else None,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    return rows


def odd_even_diff(cache: dict, labels: dict, agent_name: str) -> list[dict]:
    rows = []
    for player in ("p1", "p2"):
        odd_k = odd_n = even_k = even_n = 0
        for moves, row in cache.items():
            lbl = labels[moves]
            if lbl["trivial_weak"]:
                continue
            hit = int(row["omr_weak"])
            threat = lbl["threat"]
            if threat[f"{player}_odd"]:
                odd_k += hit
                odd_n += 1
            if threat[f"{player}_even"]:
                even_k += hit
                even_n += 1
        diff, lo, hi = two_proportion_diff_ci(odd_k, odd_n, even_k, even_n)
        rows.append(
            {
                "agent": agent_name,
                "player": player,
                "odd_n": odd_n,
                "odd_omr_weak": (odd_k / odd_n) if odd_n else None,
                "even_n": even_n,
                "even_omr_weak": (even_k / even_n) if even_n else None,
                "diff_odd_minus_even": diff,
                "diff_ci_lo": lo,
                "diff_ci_hi": hi,
            }
        )
    return rows


def az82dk_final_omr(cache: dict, labels: dict) -> dict:
    weak_hits = weak_n = strong_hits = strong_n = 0
    for moves, row in cache.items():
        lbl = labels[moves]
        n_legal, n_best = int(row["n_legal"]), int(row["n_best"])
        if not lbl["trivial_weak"]:
            weak_hits += int(row["omr_weak"])
            weak_n += 1
        if n_best != n_legal:
            strong_hits += int(row["omr_strong"])
            strong_n += 1
    return {
        "agent": "az@82dk_s50",
        "n": len(cache),
        "omr_weak_nontrivial": (weak_hits / weak_n) if weak_n else None,
        "omr_strong_nontrivial": (strong_hits / strong_n) if strong_n else None,
    }


AGENTS = (
    "heuristic",
    "minimax2",
    "minimax6",
    "td_linear",
    "td_cnn_d1",
    "td_cnn_d3",
    "az_s0",
    "az_s50",
    "az@82dk_s50",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="M7: threat x phase cross-tab from the per-position cache")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--cache-dir", type=str, default="runs/m7")
    parser.add_argument("--out-dir", type=str, default="runs/m7")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:40]
        agents = [p.stem.removeprefix("per_position_") for p in cache_dir.glob("per_position_*.csv")]
        if not agents:
            print("note: no per_position_*.csv caches found under", cache_dir, "-- nothing to analyze")
            return
    else:
        testset = load_split(args.testset, split=args.split)
        agents = [a for a in AGENTS if (cache_dir / f"per_position_{a}.csv").exists()]
    print(f"testset: {len(testset)} positions, agents: {agents}")

    labels = build_labels(testset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    crosstab_rows = []
    diff_rows = []
    for agent in agents:
        cache = load_cache(cache_dir / f"per_position_{agent}.csv")
        crosstab_rows += threat_phase_crosstab(cache, labels, agent)
        diff_rows += odd_even_diff(cache, labels, agent)

    with (out_dir / "threat_phase_crosstab.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "group", "phase", "n", "omr_weak_nontrivial", "ci_lo", "ci_hi"])
        writer.writeheader()
        writer.writerows(crosstab_rows)
    print(f"saved: {out_dir}/threat_phase_crosstab.csv ({len(crosstab_rows)} rows)")

    with (out_dir / "odd_even_diff.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["agent", "player", "odd_n", "odd_omr_weak", "even_n", "even_omr_weak", "diff_odd_minus_even", "diff_ci_lo", "diff_ci_hi"],
        )
        writer.writeheader()
        writer.writerows(diff_rows)
    print(f"saved: {out_dir}/odd_even_diff.csv ({len(diff_rows)} rows)")

    if "az@82dk_s50" in agents:
        cache = load_cache(cache_dir / "per_position_az@82dk_s50.csv")
        row = az82dk_final_omr(cache, labels)
        with (out_dir / "az82dk_final_omr.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["agent", "n", "omr_weak_nontrivial", "omr_strong_nontrivial"])
            writer.writeheader()
            writer.writerow(row)
        print(f"saved: {out_dir}/az82dk_final_omr.csv -> {row}")


if __name__ == "__main__":
    main()
