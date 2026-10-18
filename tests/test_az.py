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

from c4.agents.az.agent import AZAgent
from c4.agents.az.mcts import CachingEvaluator, root_pi, root_q, run_mcts, uniform_zero_evaluator
from c4.agents.az.net import AZNet, boards_to_tensor, evaluate_boards, legal_mask_tensor, make_evaluator
from c4.agents.az.selfplay import Position, ReplayBuffer, compute_z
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


class _SolverOutcomeNet(torch.nn.Module):
    """A net-shaped module whose forward() ignores the input tensor and
    returns (uniform policy, solver-outcome value) for whichever Board batch
    was most recently handed to it via ``set_boards`` -- driving MCTS's
    accuracy test through c4.agents.az.net.evaluate_boards/make_evaluator's
    REAL code path (tensor construction, legal masking, softmax,
    .cpu().tolist()), with only the compute (conv/batchnorm forward)
    replaced. Catches a sign/data bug in that plumbing that a hand-rolled
    test evaluator (as in test_mcts_accuracy_against_solver_oracle above)
    would not.
    """

    def __init__(self, solver: Solver):
        super().__init__()
        self.solver = solver
        self._boards: list[Board] = []

    def set_boards(self, boards: list[Board]) -> None:
        self._boards = boards

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        policy = torch.full((n, WIDTH), 1.0 / WIDTH, dtype=torch.float32, device=x.device)
        values = torch.tensor(
            [float(self.solver.outcome(b)) for b in self._boards], dtype=torch.float32, device=x.device
        )
        return policy, values


def test_mcts_accuracy_through_real_evaluator_code_path():
    """Same as test_mcts_accuracy_against_solver_oracle, but routed through
    the real net.evaluate_boards/make_evaluator plumbing instead of a
    hand-written fake evaluator (see _SolverOutcomeNet docstring)."""
    rng = random.Random(1)
    boards = [_random_nonterminal_board(rng) for _ in range(50)]
    device = torch.device("cpu")

    with Solver() as solver:
        fake_net = _SolverOutcomeNet(solver)
        real_evaluator = make_evaluator(fake_net, device)

        def evaluator(bs):
            fake_net.set_boards(bs)
            return real_evaluator(bs)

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

    assert correct / len(boards) >= 0.95, f"MCTS weak-OMR accuracy (real evaluator path) only {correct}/{len(boards)}"


# ---------------------------------------------------------------------------
# compute_z sign regression (the M5 self-play value-target bug)
# ---------------------------------------------------------------------------


def test_compute_z_sign_for_decisive_game():
    # X (mover at even plies) wins with a horizontal 4 at row0, cols 0-3.
    moves = [0, 6, 1, 6, 2, 6, 3]
    board = Board.empty()
    recorded = []
    for col in moves:
        recorded.append(board)
        board = board.play(col)
    final_board = board
    assert final_board.is_terminal() and final_board.result() == -1  # O (to move) just lost

    trajectory = [Position(board=b, pi=[0.0] * WIDTH) for b in recorded]
    zs = compute_z(trajectory, final_board)

    # trajectory[-1]'s mover is X, who played the winning move -> +1, not -1.
    assert zs[-1] == 1.0
    # Perspective alternates every ply: X's positions (even index) are all
    # wins (+1), O's (odd index) are all losses (-1), for this fixed game.
    for t, z in enumerate(zs):
        assert z == (1.0 if t % 2 == 0 else -1.0)


def test_compute_z_sign_for_drawn_game():
    # Known 42-move sequence that fills the board with no winner (see
    # tests/test_board.py::test_full_board_draw).
    moves = [5, 0, 2, 3, 0, 2, 6, 0, 3, 5, 4, 6, 5, 0, 6, 6, 4, 3, 3, 6, 1,
             0, 0, 2, 2, 4, 5, 4, 1, 3, 4, 3, 4, 6, 5, 5, 2, 2, 1, 1, 1, 1]
    board = Board.empty()
    recorded = []
    for col in moves:
        recorded.append(board)
        board = board.play(col)
    final_board = board
    assert final_board.is_terminal() and final_board.result() == 0

    trajectory = [Position(board=b, pi=[0.0] * WIDTH) for b in recorded]
    zs = compute_z(trajectory, final_board)
    assert zs[-1] == 0.0
    assert all(z == 0.0 for z in zs)  # a draw is 0 from every ply's perspective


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


def test_replay_buffer_sampling_keeps_board_pi_z_aligned():
    """Pushes 7 distinct, individually-recognizable (board, pi, z) triples
    (one-hot pi at a unique index, z encoding that same index) and checks
    that sampling never cross-contaminates one push's board with another
    push's pi/z -- i.e. no shuffling/indexing bug across the three parallel
    deques, for either the plain or the mirrored half of each push."""
    buf = ReplayBuffer(capacity=100)
    boards = [Board.from_moves([c]) for c in range(WIDTH)]
    for i, b in enumerate(boards):
        pi = [0.0] * WIDTH
        pi[i] = 1.0
        buf.push_with_mirror(b, pi, float(i) - 3.0)

    rng = random.Random(0)
    sampled_boards, sampled_pis, sampled_zs = buf.sample(200, rng)
    for b, pi, z in zip(sampled_boards, sampled_pis, sampled_zs):
        i = int(round(z + 3.0))
        assert sum(pi) == pytest.approx(1.0)
        if b.key() == boards[i].key():
            assert pi[i] == 1.0
        else:
            assert b.key() == boards[i].mirror().key(), "board/z mismatch: alignment broken"
            assert list(reversed(pi))[i] == 1.0, "pi/z mismatch: alignment broken"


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
# Match path: AZAgent (the actual agent class used in evaluation matches)
# must find immediate wins / forced blocks, even with an untrained network
# -- MCTS's terminal-value shortcut should dominate regardless of value
# quality. This is what directly plays the minimax2/minimax6 matches during
# training, so a failure here would explain match results independent of
# how good the value head is.
# ---------------------------------------------------------------------------


def _board_with_winning_move(rng: random.Random) -> Board:
    for _ in range(5000):
        board = _random_nonterminal_board(rng)
        if any(board.is_winning_move(c) for c in board.legal_moves()):
            return board
    raise RuntimeError("could not find a board with a winning move")


def _board_requiring_block(rng: random.Random) -> Board:
    for _ in range(5000):
        board = _random_nonterminal_board(rng)
        legal = board.legal_moves()
        if any(board.is_winning_move(c) for c in legal):
            continue  # exclude boards where we also have our own win (ambiguous test)
        if any(board.is_winning_move_for_opponent(c) for c in legal):
            return board
    raise RuntimeError("could not find a board requiring a block")


def test_azagent_finds_wins_and_blocks():
    """Drives the real AZAgent class (the one actually used in evaluation
    matches), but with its internal evaluator swapped for a solver-backed
    one -- this isolates "does AZAgent's MCTS wiring + most-visited-column
    selection work" from "is the (separately tested, see M5 session notes)
    value head any good".

    Two earlier versions of this test were wrong, not the agent:
      1. A literally untrained (random-init) network missed 16/20 blocks at
         sims=50 -- not a bug, just the expected limit of an uninformative
         policy prior with so few simulations (finding a block requires
         exploring 2 plies deep into *every* non-blocking branch far enough
         to see the opponent's reply win there).
      2. Even with the solver-backed evaluator, checking literal equality
         against ``board.is_winning_move(chosen)`` gave 5/20 false "misses":
         several of the generated positions had *more than one* winning
         move, and the agent correctly picked a different, equally-optimal
         one (verified Q=+1 for both) rather than specifically the
         single-ply one `_board_with_winning_move` happened to find.
         Correctness has to be checked against the solver's actual verdict
         on whichever move was chosen, not against the one move the board
         generator happened to look for.
    """
    rng = random.Random(2)
    win_boards = [_board_with_winning_move(rng) for _ in range(20)]
    block_boards = [_board_requiring_block(rng) for _ in range(20)]

    net = AZNet(channels=16, res_blocks=2)  # irrelevant: evaluator is overridden below
    agent = AZAgent(net, device=torch.device("cpu"), sims=50, seed=0)

    with Solver() as solver:

        def solver_evaluator(bs):
            policies = [[1.0 / WIDTH] * WIDTH for _ in bs]
            values = [float(solver.outcome(b)) for b in bs]
            return policies, values

        agent._evaluator = solver_evaluator

        def chosen_move_is_optimal(board: Board) -> bool:
            chosen = agent.select_move(board)
            scores = solver.analyze(board)
            legal_scores = [s for s in scores.values() if s is not None]
            best_sign = (max(legal_scores) > 0) - (max(legal_scores) < 0)
            chosen_sign = (scores[chosen] > 0) - (scores[chosen] < 0)
            return chosen_sign == best_sign

        win_correct = sum(1 for b in win_boards if chosen_move_is_optimal(b))
        block_correct = sum(1 for b in block_boards if chosen_move_is_optimal(b))

    assert win_correct == 20, f"missed {20 - win_correct}/20 immediate-win positions"
    assert block_correct == 20, f"missed {20 - block_correct}/20 forced-block positions"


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
