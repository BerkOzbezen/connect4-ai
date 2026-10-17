"""Tests for the TD self-play value network, agent, and training pipeline.

This is the most important test file in M4: correctness of the perspective
rule and the TD(lambda) target computation matters far more here than usual,
since a sign error would silently train the network to play *against*
itself and nothing downstream (OMR, games) would obviously scream about it
until much later.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn as nn

from c4.agents.td_agent import TDAgent
from c4.agents.td_net import LinearValueNet, build_net
from c4.agents.td_train import ReplayBuffer, Step, compute_targets, train
from c4.board import Board

SMOKE_TESTSET = Path("data/testset_smoke.jsonl")


class ConstantNet(nn.Module):
    """A net that outputs a fixed V regardless of input -- used to check
    that q() for an immediate winning move is +1 no matter what the
    (possibly adversarial) learned value would otherwise suggest."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0],), self.value, dtype=torch.float32)

    def to_batch(self, boards, device):
        return torch.zeros(len(boards), 1, device=device)


# ---------------------------------------------------------------------------
# q() perspective
# ---------------------------------------------------------------------------


def test_q_immediate_win_is_plus_one_and_argmax_regardless_of_v():
    board = Board.from_moves([0, 6, 1, 6, 2, 6])
    assert board.is_winning_move(3)
    for const_v in (-0.9999, 0.0, 0.9999):
        agent = TDAgent(ConstantNet(const_v), depth=1, seed=0)
        scores = agent.move_scores(board)
        assert scores[3] == 1.0
        assert scores[3] == max(scores.values())
        assert agent.select_move(board) == 3


# ---------------------------------------------------------------------------
# TD(lambda) target computation
# ---------------------------------------------------------------------------


def _step(v_child: float = 0.0, is_greedy: bool = True, terminal_result=None) -> Step:
    # board/col are irrelevant to compute_targets; use a placeholder board.
    return Step(board=Board.empty(), col=0, is_greedy=is_greedy, v_child=v_child, child_terminal_result=terminal_result)


def test_targets_lambda_one_no_exploration_equals_final_result_alternating_sign():
    # 3-ply trajectory, all greedy, ending in a win (child_terminal_result=-1
    # means the mover at the last step won).
    traj = [
        _step(v_child=0.3, is_greedy=True),
        _step(v_child=0.5, is_greedy=True),
        _step(v_child=0.0, is_greedy=True, terminal_result=-1),
    ]
    targets = compute_targets(traj, lam=1.0)
    assert targets == [1.0, -1.0, 1.0]


def test_targets_lambda_zero_is_one_step_td():
    traj = [
        _step(v_child=0.3, is_greedy=True),
        _step(v_child=0.5, is_greedy=True),
        _step(v_child=0.0, is_greedy=True, terminal_result=-1),
    ]
    targets = compute_targets(traj, lam=0.0)
    assert targets[2] == 1.0
    assert targets[1] == -0.5
    assert targets[0] == -0.3


def test_targets_draw_is_zero():
    traj = [_step(v_child=0.2, is_greedy=True, terminal_result=0)]
    targets = compute_targets(traj, lam=0.7)
    assert targets == [0.0]


def test_targets_exploration_cuts_the_trace_regardless_of_lambda():
    # step[1] (the move made *at* s_1) is NOT greedy -> target[0] must be cut
    # to -v_child[0], ignoring both lambda and target[1] entirely.
    traj = [
        _step(v_child=0.3, is_greedy=True),
        _step(v_child=0.5, is_greedy=False),
        _step(v_child=0.0, is_greedy=True, terminal_result=-1),
    ]
    for lam in (0.0, 0.5, 1.0):
        targets = compute_targets(traj, lam=lam)
        assert targets[2] == 1.0
        assert targets[0] == -0.3  # cut, independent of lambda and targets[1]


# ---------------------------------------------------------------------------
# Mirror augmentation
# ---------------------------------------------------------------------------


def test_replay_buffer_mirror_gets_the_same_target():
    buf = ReplayBuffer(capacity=100)
    board = Board.from_moves([3, 2, 4, 1])
    buf.push_with_mirror(board, 0.42)
    assert len(buf) == 2
    assert buf.boards[0].position == board.position and buf.boards[0].mask == board.mask
    assert buf.boards[1].position == board.mirror().position and buf.boards[1].mask == board.mirror().mask
    assert buf.targets[0] == buf.targets[1] == 0.42


# ---------------------------------------------------------------------------
# Overfit test
# ---------------------------------------------------------------------------


def _random_boards(rng, n: int) -> list[Board]:
    # Distinct boards are important here: if the same board appeared twice
    # with two different targets (easy to happen by accident, e.g. the empty
    # board sampled more than once), no net could fit both and the "overfit"
    # assertion would (correctly) fail for a reason unrelated to the net.
    import random as _random

    local_rng = _random.Random(rng)
    boards: list[Board] = []
    seen: set[int] = set()
    while len(boards) < n:
        b = Board.empty()
        for _ in range(local_rng.randint(1, 20)):
            if b.is_terminal():
                break
            b = b.play(local_rng.choice(b.legal_moves()))
        if b.key() not in seen:
            seen.add(b.key())
            boards.append(b)
    return boards


def test_net_can_overfit_a_small_fixed_set():
    # 10 distinct boards: few enough that even the 19-parameter "linear" net
    # (18 features + bias) can drive the loss to ~0, not just the CNN.
    boards = _random_boards(123, 10)
    targets = torch.tensor([((i % 5) - 2) / 2.0 for i in range(10)], dtype=torch.float32)

    for arch in ("cnn", "linear"):
        torch.manual_seed(42)  # deterministic init -- unseeded init made this test flaky
        device = torch.device("cpu")
        net = build_net(arch).to(device)

        optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
        x = net.to_batch(boards, device)
        net.train()
        final_loss = None
        for _ in range(800):
            pred = net(x)
            loss = torch.nn.functional.mse_loss(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = loss.item()
        assert final_loss < 0.01, f"{arch}: final loss {final_loss} too high to call this overfit"


# ---------------------------------------------------------------------------
# Tiny end-to-end training smoke test (fast; the real ~2 minute smoke run is
# done manually via scripts/train_td.py, see the session report)
# ---------------------------------------------------------------------------


def test_train_smoke_tiny(tmp_path):
    if not SMOKE_TESTSET.exists():
        import pytest

        pytest.skip(f"{SMOKE_TESTSET} not found")

    config = {
        "arch": "linear",
        "lr": 1e-3,
        "batch_size": 8,
        "parallel_games": 4,
        "lambda": 0.7,
        "exploration": {"type": "epsilon_greedy", "epsilon_start": 0.2, "epsilon_end": 0.05},
        "total_games": 20,
        "eval_every": 20,
        "buffer_size": 2000,
        "updates_per_iter": 2,
        "opening_max_moves": 2,
        "seed": 0,
        "testset_path": str(SMOKE_TESTSET),
        "eval_subset_size": 20,
    }
    run_dir = tmp_path / "td_tiny"
    train(config, run_dir)

    metrics_path = run_dir / "metrics.csv"
    assert metrics_path.exists()
    with metrics_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1

    ckpts = list(run_dir.glob("ckpt_*.pt"))
    assert len(ckpts) >= 1
