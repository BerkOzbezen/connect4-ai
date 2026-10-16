"""Print a quick summary of a generated test set: phase distribution,
outcome distribution, trivial-position ratio, and average n_best.

Usage:
    python scripts/summarize_testset.py data/testset_v1.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.eval.testset import PHASES, load_testset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a testset JSONL file")
    parser.add_argument("path", type=str, nargs="?", default="data/testset_v1.jsonl")
    args = parser.parse_args()

    records = load_testset(Path(args.path))
    n = len(records)
    if n == 0:
        print("empty testset")
        return

    phase_counts = Counter(r["phase"] for r in records)
    outcome_counts = Counter(r["outcome"] for r in records)
    trivial_count = sum(1 for r in records if r["trivial"])
    avg_n_best = sum(r["n_best"] for r in records) / n

    print(f"n = {n}")
    print("phase dagilimi:")
    for phase in PHASES:
        c = phase_counts.get(phase, 0)
        print(f"  {phase:9s}: {c:5d} ({c / n:.1%})")
    print("outcome dagilimi (sirasi gelenin perspektifinden):")
    for outcome in (1, 0, -1):
        c = outcome_counts.get(outcome, 0)
        print(f"  {outcome:+d}: {c:5d} ({c / n:.1%})")
    print(f"trivial oran: {trivial_count}/{n} ({trivial_count / n:.1%})")
    print(f"ortalama n_best: {avg_n_best:.2f}")


if __name__ == "__main__":
    main()
