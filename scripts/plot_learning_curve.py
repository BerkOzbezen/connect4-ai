"""Plot one or more training runs' learning curves: OMR-weak (nontrivial)
vs. games played (or wall-clock minutes), with horizontal dashed reference
lines for each baseline agent's OMR-weak (nontrivial) from the most recent
runs/baselines_*/omr.csv.

Works for both TD runs (metrics.csv column "omr_weak_nontrivial") and AZ
runs (column "omr_weak_nontrivial_mcts" -- the MCTS-based eval mode).

Usage:
    python scripts/plot_learning_curve.py runs/td_cnn_run1 runs/az_run1 --x games
    python scripts/plot_learning_curve.py runs/td_cnn_run1 --x minutes
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Candidate OMR columns to look for, in priority order (TD, then AZ/MCTS-mode).
_OMR_COLUMNS = ("omr_weak_nontrivial", "omr_weak_nontrivial_mcts")


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _latest_baselines_omr(runs_dir: Path) -> list[dict]:
    candidates = sorted(runs_dir.glob("baselines_*/omr.csv"))
    if not candidates:
        return []
    return _read_csv(candidates[-1])


def _omr_column(rows: list[dict]) -> str:
    for col in _OMR_COLUMNS:
        if rows and col in rows[0]:
            return col
    raise ValueError(f"no known OMR column found (looked for {_OMR_COLUMNS})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot one or more runs' learning curves")
    parser.add_argument("run_dirs", type=str, nargs="+")
    parser.add_argument("--x", choices=("games", "minutes"), default="games")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--runs-root", type=str, default="runs")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))

    for run_dir_str in args.run_dirs:
        run_dir = Path(run_dir_str)
        rows = _read_csv(run_dir / "metrics.csv")
        omr_col = _omr_column(rows)

        if args.x == "games":
            xs = [int(r["games_played"]) for r in rows]
        else:
            xs = [float(r.get("elapsed_total_s", 0.0) or 0.0) / 60.0 for r in rows]
        ys = [float(r[omr_col]) for r in rows if r[omr_col] not in ("", "None")]

        ax.plot(xs[: len(ys)], ys, marker="o", label=run_dir.name)

    baselines = _latest_baselines_omr(Path(args.runs_root))
    for row in baselines:
        name = row["agent"]
        value = row.get("omr_weak_nontrivial")
        if not value or value == "None":
            continue
        ax.axhline(float(value), linestyle="--", linewidth=1, alpha=0.7, label=f"{name} (baseline)")

    ax.set_xlabel("self-play games" if args.x == "games" else "wall-clock minutes")
    ax.set_ylabel("OMR-weak (nontrivial)")
    ax.set_title("Self-play learning curve(s)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    names = "_".join(Path(r).name for r in args.run_dirs)
    out_path = Path(args.out) if args.out else Path("reports/figures") / f"{names}_learning_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
