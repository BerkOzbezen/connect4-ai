"""Generate a solver-labeled Connect Four test set.

Usage:
    python scripts/generate_testset.py --n 5000 --seed 0 --out data/testset_v1.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.eval.testset import generate_testset, save_testset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a solver-labeled Connect Four test set")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.5)
    parser.add_argument("--out", type=str, default="data/testset_v1.jsonl")
    args = parser.parse_args()

    start = time.perf_counter()
    records = generate_testset(args.n, seed=args.seed, epsilon=args.epsilon)
    elapsed = time.perf_counter() - start

    out_path = Path(args.out)
    save_testset(records, out_path)
    print(f"{len(records)} pozisyon -> {out_path} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
