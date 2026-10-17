"""Agent that plays using a learned value network V(s) (no solver knowledge).

q(c) for a legal column c, from the perspective of the player to move:
  - +1 if c wins immediately
  -  0 if c fills the board with no winner (draw)
  - -V(child) otherwise

depth=1 just argmaxes q. depth>1 runs negamax + alpha-beta with the learned
V as the leaf evaluation, using a *full* (-inf, inf) window for every root
move (see MinimaxAgent for why a shared narrowing root window would corrupt
the non-best columns' reported scores).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import torch

from c4.agents.base import Agent
from c4.agents.minimax_agent import CENTER_COL_WEIGHT
from c4.agents.td_net import build_net, evaluate_boards
from c4.board import WIDTH, Board

_COLUMN_ORDER = sorted(range(WIDTH), key=lambda c: -CENTER_COL_WEIGHT[c])


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TDAgent(Agent):
    name = "td"

    def __init__(
        self,
        net: torch.nn.Module,
        device: Optional[torch.device] = None,
        depth: int = 1,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        self.device = device or default_device()
        self.net = net.to(self.device)
        self.net.eval()
        self.depth = depth
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        depth: int = 1,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> "TDAgent":
        device = device or default_device()
        ckpt = torch.load(path, map_location=device, weights_only=False)
        net = build_net(ckpt["arch"])
        net.load_state_dict(ckpt["model_state"])
        return cls(net, device=device, depth=depth, seed=seed, name=name)

    def _V(self, board: Board) -> float:
        return evaluate_boards(self.net, [board], self.device).item()

    def _ordered_moves(self, board: Board) -> list[int]:
        legal = set(board.legal_moves())
        return [col for col in _COLUMN_ORDER if col in legal]

    def _negamax(self, board: Board, depth: int, alpha: float, beta: float) -> float:
        if board.is_terminal():
            return float(board.result())
        if depth == 0:
            return self._V(board)

        best = -math.inf
        for col in self._ordered_moves(board):
            child = board.play(col)
            score = -self._negamax(child, depth - 1, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def move_scores(self, board: Board) -> dict[int, float]:
        # Full window per root column -- see MinimaxAgent.move_scores.
        scores: dict[int, float] = {}
        for col in self._ordered_moves(board):
            child = board.play(col)
            scores[col] = -self._negamax(child, self.depth - 1, -math.inf, math.inf)
        return scores

    def select_move(self, board: Board) -> int:
        scores = self.move_scores(board)
        best = max(scores.values())
        best_cols = [col for col, s in scores.items() if s == best]
        return self.rng.choice(best_cols)
