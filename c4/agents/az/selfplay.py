"""Self-play game generation for AlphaZero-lite training.

Every move of every game is produced by (noisy, root-Dirichlet) MCTS:
P independent games are advanced in lockstep so ``run_mcts`` can batch its
network calls across all of them. For the first ``temp_moves`` plies a move
is sampled proportional to the visit-count distribution pi (tau=1); after
that, the most-visited move is played deterministically.

No opening-move prefix is used here (unlike TD training) -- Dirichlet noise
at the root plus temperature sampling already gives self-play games enough
variety, matching standard AlphaZero practice.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

from c4.agents.az.mcts import CachingEvaluator, Node, root_pi, run_mcts
from c4.agents.az.net import AZNet, make_evaluator
from c4.board import WIDTH, Board


@dataclass
class Position:
    board: Board
    pi: list[float]


def play_batch_games(
    net: AZNet,
    device,
    n_games: int,
    sims: int,
    c_puct: float,
    temp_moves: int,
    dirichlet_alpha: float,
    dirichlet_eps: float,
    q_init: float,
    rng: random.Random,
    use_amp: bool = False,
    fast_io: bool = False,
    use_cache: bool = False,
) -> tuple[list[list[Position]], list[Board], Optional[float]]:
    """Play ``n_games`` self-play games to completion.

    Returns (trajectories, final_boards, cache_hit_rate): trajectories[i]
    is the list of (board, pi) recorded for game i (z is filled in
    separately, see compute_z), final_boards[i] is the terminal board that
    game ended on, cache_hit_rate is None unless use_cache=True.

    With ``use_cache``, a fresh board.key()-based cache (see
    CachingEvaluator) is created for this call only -- correct as long as
    the network doesn't change mid-call, which it doesn't (this is exactly
    one self-play generation phase of one training iteration).
    """
    net.eval()  # once per call, not once per simulation -- see net.evaluate_boards
    base_evaluator = make_evaluator(net, device, use_amp=use_amp, fast_io=fast_io)
    cache = CachingEvaluator(base_evaluator) if use_cache else None
    evaluator = cache if cache is not None else base_evaluator
    boards: list[Board] = [Board.empty() for _ in range(n_games)]
    trajectories: list[list[Position]] = [[] for _ in range(n_games)]
    ply = [0] * n_games
    active = list(range(n_games))

    while active:
        active_boards = [boards[i] for i in active]
        roots: list[Node] = run_mcts(
            evaluator,
            active_boards,
            sims=sims,
            c_puct=c_puct,
            q_init=q_init,
            add_dirichlet_noise=True,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_eps=dirichlet_eps,
            rng=rng,
        )

        new_active = []
        for i, root in zip(active, roots):
            pi = root_pi(root)
            trajectories[i].append(Position(board=boards[i], pi=pi))

            if ply[i] < temp_moves:
                col = rng.choices(range(WIDTH), weights=pi, k=1)[0]
            else:
                best = max(child.N for child in root.children.values())
                best_cols = [a for a, child in root.children.items() if child.N == best]
                col = rng.choice(best_cols)

            boards[i] = boards[i].play(col)
            ply[i] += 1
            if not boards[i].is_terminal():
                new_active.append(i)
        active = new_active

    hit_rate = cache.hit_rate if cache is not None else None
    return trajectories, boards, hit_rate


def compute_z(trajectory: list[Position], final_board: Board) -> list[float]:
    """Game outcome z for every recorded position, from that position's
    mover's perspective (full Monte-Carlo return, no bootstrapping).

    trajectory[-1].board is the position *before* the decisive (winning, or
    board-filling) move -- its mover is the opposite side from
    final_board's own to-move player (one more ply has been played by the
    time we reach final_board). final_board.result() is already from
    final_board's mover's perspective (the loser, or a drawer), so it must
    be negated to get trajectory[-1]'s mover's (the winner's, or a
    drawer's) perspective. Negation is a no-op for a draw (0 == -0), which
    is exactly why this sign bug survived: it only corrupted decisive
    games, not draws.
    """
    n = len(trajectory)
    zs = [0.0] * n
    zs[-1] = -float(final_board.result())
    for t in range(n - 2, -1, -1):
        zs[t] = -zs[t + 1]
    return zs


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.boards: deque = deque(maxlen=capacity)
        self.pis: deque = deque(maxlen=capacity)
        self.zs: deque = deque(maxlen=capacity)

    def push_with_mirror(self, board: Board, pi: list[float], z: float) -> None:
        self.boards.append(board)
        self.pis.append(pi)
        self.zs.append(z)
        self.boards.append(board.mirror())
        self.pis.append(list(reversed(pi)))
        self.zs.append(z)

    def __len__(self) -> int:
        return len(self.boards)

    def sample(self, batch_size: int, rng: random.Random):
        n = len(self.boards)
        idx = [rng.randrange(n) for _ in range(batch_size)]
        return (
            [self.boards[i] for i in idx],
            [self.pis[i] for i in idx],
            [self.zs[i] for i in idx],
        )
