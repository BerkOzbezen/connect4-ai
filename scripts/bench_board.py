"""Benchmark the bitboard engine: play random games for a fixed duration
and report how many games (and plies) per second the engine can do.

Usage:
    python scripts/bench_board.py --seed 0 --seconds 10
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

# Allow running as `python scripts/bench_board.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.board import Board  # noqa: E402


def play_random_game(rng: random.Random) -> int:
    board = Board.empty()
    while not board.is_terminal():
        board = board.play(rng.choice(board.legal_moves()))
    return board.num_moves


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark random-play throughput of c4.board.Board")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    games = 0
    plies = 0
    start = time.perf_counter()
    deadline = start + args.seconds
    while time.perf_counter() < deadline:
        plies += play_random_game(rng)
        games += 1
    elapsed = time.perf_counter() - start

    print(f"games:        {games}")
    print(f"plies:        {plies}")
    print(f"elapsed (s):  {elapsed:.3f}")
    print(f"games/sec:    {games / elapsed:.1f}")
    print(f"plies/sec:    {plies / elapsed:.1f}")


if __name__ == "__main__":
    main()
