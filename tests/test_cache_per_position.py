"""Tests for scripts/cache_per_position.py: batched multi-tree MCTS must
give the same search result (and therefore agent choice) regardless of
how many boards are batched together, and the per-position cache CSV
format must round-trip correctly."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.az.train import default_device  # noqa: E402
from c4.board import Board  # noqa: E402
from scripts.cache_per_position import batched_az_select_moves, cache_agent  # noqa: E402


def _random_boards(n: int, seed: int) -> list[Board]:
    rng = random.Random(seed)
    boards = []
    while len(boards) < n:
        board = Board.empty()
        for _ in range(rng.randrange(0, 20)):
            if board.is_terminal():
                break
            board = board.play(rng.choice(board.legal_moves()))
        if not board.is_terminal():
            boards.append(board)
    return boards


def test_batched_mcts_matches_sequential_on_100_positions():
    device = default_device()
    net = AZNet(channels=8, res_blocks=1).to(device)
    net.eval()
    boards = _random_boards(100, seed=0)

    sequential = batched_az_select_moves(net, device, boards, sims=8, c_puct=2.0, seed=0, chunk_size=1)
    batched = batched_az_select_moves(net, device, boards, sims=8, c_puct=2.0, seed=0, chunk_size=16)
    assert sequential == batched


def test_batched_mcts_sims0_matches_sequential():
    device = default_device()
    net = AZNet(channels=8, res_blocks=1).to(device)
    net.eval()
    boards = _random_boards(50, seed=1)

    sequential = batched_az_select_moves(net, device, boards, sims=0, c_puct=2.0, seed=0, chunk_size=1)
    batched = batched_az_select_moves(net, device, boards, sims=0, c_puct=2.0, seed=0, chunk_size=32)
    assert sequential == batched


def test_cache_agent_writes_expected_columns(tmp_path):
    from c4.agents.random_agent import RandomAgent

    testset = [
        {"moves": "33", "phase": "opening", "n_legal": 7, "n_best": 3, "scores": [1, 0, -1, 1, 0, -1, 1]},
        {"moves": "3344", "phase": "opening", "n_legal": 7, "n_best": 1, "scores": [0, 0, 0, 1, 0, 0, 0]},
    ]
    agent = RandomAgent(seed=0, name="random")
    out_csv = tmp_path / "per_position_random.csv"
    errors = cache_agent(agent, testset, out_csv)
    assert 0 <= errors <= len(testset)

    import csv

    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert set(rows[0].keys()) == {"moves", "phase", "n_legal", "n_best", "move", "omr_weak", "omr_strong"}
