"""Plot the TD training learning curve: games played vs OMR-weak
(nontrivial), with horizontal dashed reference lines for each baseline
agent's OMR-weak (nontrivial) from the most recent runs/baselines_*/omr.csv.

Usage:
    python scripts/plot_learning_curve.py runs/td_cnn_run1 --out reports/figures/td_cnn_learning_curve.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _latest_baselines_omr(runs_dir: Path) -> list[dict]:
    candidates = sorted(runs_dir.glob("baselines_*/omr.csv"))
    if not candidates:
        return []
    return _read_csv(candidates[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a TD run's learning curve")
    parser.add_argument("run_dir", type=str)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--runs-root", type=str, default="runs")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    rows = _read_csv(run_dir / "metrics.csv")
    games = [int(r["games_played"]) for r in rows]
    omr = [float(r["omr_weak_nontrivial"]) for r in rows if r["omr_weak_nontrivial"] not in ("", "None")]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(games, omr, marker="o", label=run_dir.name)

    baselines = _latest_baselines_omr(Path(args.runs_root))
    for row in baselines:
        name = row["agent"]
        value = row.get("omr_weak_nontrivial")
        if not value or value == "None":
            continue
        ax.axhline(float(value), linestyle="--", linewidth=1, alpha=0.7, label=f"{name} (baseline)")

    ax.set_xlabel("self-play games")
    ax.set_ylabel("OMR-weak (nontrivial)")
    ax.set_title("TD self-play learning curve")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    out_path = Path(args.out) if args.out else Path("reports/figures") / f"{run_dir.name}_learning_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
