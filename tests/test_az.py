"""Tests for the AlphaZero-lite MCTS, network, and training pipeline.

The MCTS accuracy test is the most important one here: it checks that the
*search mechanics* (selection, expansion, backup, perspective sign-flips)
are correct by plugging in a network-free evaluator backed by the exact
solver outcome, so any remaining error must be in the search itself, not in
a half-trained network's noisy value estimates.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import pytest
import torch

from c4.agents.az.mcts import CachingEvaluator, root_pi, root_q, run_mcts, uniform_zero_evaluator
from c4.agents.az.net import AZNet, boards_to_tensor, evaluate_boards, legal_mask_tensor, make_evaluator
from c4.agents.az.selfplay import ReplayBuffer
from c4.agents.az.train import policy_value_loss, train
from c4.board import WIDTH, Board
from c4.solver import Solver

SMOKE_TESTSET = Path("data/testset_smoke.jsonl")

_WIN_BOARD = Board.from_moves([0, 6, 1, 6, 2, 6])  # col 3 wins immediately
_BLOCK_BOARD = Board.from_moves([0, 6, 1, 6, 2])  # O to move, must block col 3


# ---------------------------------------------------------------------------
# MCTS mechanics with a network-free evaluator (uniform prior, value 0)
# ---------------------------------------------------------------------------


def test_mcts_finds_immediate_win_with_uniform_zero_evaluator():
    roots = run_mcts(uniform_zero_evaluator, [_WIN_BOARD], sims=200, c_puct=2.0)
    root = roots[0]
    best = max(root.children.items(), key=lambda kv: kv[1].N)[0]
    assert best == 3


def test_mcts_blocks_single_threat_with_uniform_zero_evaluator():
    roots = run_mcts(uniform_zero_evaluator, [_BLOCK_BOARD], sims=200, c_puct=2.0)
    root = roots[0]
    best = max(root.children.items(), key=lambda kv: kv[1].N)[0]
    assert best == 3


def test_mcts_winning_move_root_q_converges_near_one():
    roots = run_mcts(uniform_zero_evaluator, [_WIN_BOARD], sims=200, c_puct=2.0)
    q = root_q(roots[0])
    assert q[3] > 0.9


# ---------------------------------------------------------------------------
# MCTS accuracy test: a solver-backed evaluator (uniform prior, exact solver
# outcome as value) -- the solver is used ONLY here, as an oracle for
# testing, never for training.
# ---------------------------------------------------------------------------


def _random_nonterminal_board(rng: random.Random, max_moves: int = 30) -> Board:
    while True:
        board = Board.empty()
        target = rng.randint(0, max_moves)
        for _ in range(target):
            if board.is_terminal():
                break
            board = board.play(rng.choice(board.legal_moves()))
        if not board.is_terminal():
            return board


def test_mcts_accuracy_against_solver_oracle():
    rng = random.Random(0)
    boards = [_random_nonterminal_board(rng) for _ in range(50)]

    with Solver() as solver:

        def evaluator(bs):
            policies = [[1.0 / WIDTH] * WIDTH for _ in bs]
            values = [float(solver.outcome(b)) for b in bs]
            return policies, values

        correct = 0
        for board in boards:
            roots = run_mcts(evaluator, [board], sims=200, c_puct=2.0)
            root = roots[0]
            chosen = max(root.children.items(), key=lambda kv: kv[1].N)[0]

            scores = solver.analyze(board)
            legal_scores = [s for s in scores.values() if s is not None]
            max_score = max(legal_scores)
            true_sign = (max_score > 0) - (max_score < 0)
            chosen_sign = (scores[chosen] > 0) - (scores[chosen] < 0)
            if chosen_sign == true_sign:
                correct += 1

    assert correct / len(boards) >= 0.95, f"MCTS weak-OMR accuracy only {correct}/{len(boards)}"


# ---------------------------------------------------------------------------
# Performance-optimization correctness (cache, fp16 autocast)
# ---------------------------------------------------------------------------


def test_cached_and_uncached_mcts_give_the_same_pi():
    device = torch.device("cpu")
    torch.manual_seed(0)
    net = AZNet(channels=16, res_blocks=2).to(device)
    net.eval()
    base_evaluator = make_evaluator(net, device)
    board = Board.from_moves([3, 2, 4])

    rng1 = random.Random(123)
    roots1 = run_mcts(
        base_evaluator, [board], sims=50, c_puct=2.0,
        add_dirichlet_noise=True, dirichlet_alpha=1.0, dirichlet_eps=0.25, rng=rng1,
    )
    pi_uncached = root_pi(roots1[0])

    cached_evaluator = CachingEvaluator(base_evaluator)
    rng2 = random.Random(123)
    roots2 = run_mcts(
        cached_evaluator, [board], sims=50, c_puct=2.0,
        add_dirichlet_noise=True, dirichlet_alpha=1.0, dirichlet_eps=0.25, rng=rng2,
    )
    pi_cached = root_pi(roots2[0])
    assert pi_cached == pi_uncached

    # A single MCTS search rarely transposes into a board it already has
    # cached, so hits can legitimately be 0 so far. Re-searching the exact
    # same (now-cached) board's mirror must hit, proving the cache (and its
    # mirror-awareness) actually engages.
    run_mcts(
        cached_evaluator, [board.mirror()], sims=10, c_puct=2.0,
        add_dirichlet_noise=True, dirichlet_alpha=1.0, dirichlet_eps=0.25, rng=rng2,
    )
    assert cached_evaluator.hits > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast only applies on CUDA")
def test_amp_value_close_to_fp32():
    device = torch.device("cuda")
    torch.manual_seed(0)
    net = AZNet(channels=64, res_blocks=5).to(device)
    net.eval()
    boards = _distinct_random_boards(7, 20)

    _, value_fp32 = evaluate_boards(net, boards, device, use_amp=False)
    _, value_fp16 = evaluate_boards(net, boards, device, use_amp=True)

    max_diff = (value_fp32 - value_fp16).abs().max().item()
    assert max_diff < 1e-2, f"fp16 vs fp32 value diff too large: {max_diff}"


# ---------------------------------------------------------------------------
# Mirror augmentation
# ---------------------------------------------------------------------------


def test_replay_buffer_mirror_flips_board_and_pi_together():
    board = Board.from_moves([3, 2, 4, 1])
    pi = [0.1, 0.2, 0.05, 0.3, 0.15, 0.1, 0.1]
    buf = ReplayBuffer(capacity=10)
    buf.push_with_mirror(board, pi, 0.5)
    assert len(buf) == 2
    assert buf.boards[1].position == board.mirror().position
    assert buf.boards[1].mask == board.mirror().mask
    assert buf.pis[0] == pi
    assert buf.pis[1] == list(reversed(pi))
    assert buf.zs[0] == buf.zs[1] == 0.5


# ---------------------------------------------------------------------------
# Overfit test
# ---------------------------------------------------------------------------


def _distinct_random_boards(seed: int, n: int) -> list[Board]:
    rng = random.Random(seed)
    boards: list[Board] = []
    seen: set[int] = set()
    while len(boards) < n:
        b = Board.empty()
        for _ in range(rng.randint(1, 20)):
            if b.is_terminal():
                break
            b = b.play(rng.choice(b.legal_moves()))
        if b.key() not in seen:
            seen.add(b.key())
            boards.append(b)
    return boards


def test_net_can_overfit_a_small_fixed_set():
    torch.manual_seed(42)
    device = torch.device("cpu")
    net = AZNet(channels=16, res_blocks=2).to(device)

    boards = _distinct_random_boards(123, 12)
    pis = []
    zs = []
    for i, b in enumerate(boards):
        legal = b.legal_moves()
        pi = [0.0] * WIDTH
        pi[legal[i % len(legal)]] = 1.0
        pis.append(pi)
        zs.append(((i % 5) - 2) / 2.0)

    x = boards_to_tensor(boards, device)
    mask = legal_mask_tensor(boards, device)
    target_pi = torch.tensor(pis, dtype=torch.float32)
    target_z = torch.tensor(zs, dtype=torch.float32)

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    net.train()
    first_loss = None
    final_loss = None
    for i in range(300):
        logits, value = net(x)
        policy_loss, value_loss = policy_value_loss(logits, value, target_pi, target_z, mask)
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i == 0:
            first_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < first_loss * 0.1, f"loss barely moved: {first_loss} -> {final_loss}"


# ---------------------------------------------------------------------------
# Tiny end-to-end training smoke test (the real ~2 minute smoke run is done
# manually via scripts/train_az.py, see the session report)
# ---------------------------------------------------------------------------


def test_train_smoke_tiny(tmp_path):
    if not SMOKE_TESTSET.exists():
        pytest.skip(f"{SMOKE_TESTSET} not found")

    config = {
        "res_blocks": 2,
        "channels": 16,
        "sims": 10,
        "c_puct": 2.0,
        "dirichlet_alpha": 1.0,
        "dirichlet_eps": 0.25,
        "temp_moves": 4,
        "parallel_games": 4,
        "games_per_iter": 4,
        "train_steps_per_iter": 2,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "buffer_positions": 2000,
        "total_games": 12,
        "eval_every": 12,
        "eval_sims": 5,
        "seed": 0,
        "testset_path": str(SMOKE_TESTSET),
        "eval_subset_size": 15,
    }
    run_dir = tmp_path / "az_tiny"
    train(config, run_dir)

    metrics_path = run_dir / "metrics.csv"
    assert metrics_path.exists()
    with metrics_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1

    ckpts = list(run_dir.glob("ckpt_*.pt"))
    assert len(ckpts) >= 1
