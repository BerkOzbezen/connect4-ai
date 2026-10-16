"""Uniformly-random baseline agent."""

from __future__ import annotations

import random
from typing import Optional

from c4.agents.base import Agent
from c4.board import Board


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: Optional[int] = None, name: Optional[str] = None) -> None:
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name

    def select_move(self, board: Board) -> int:
        return self.rng.choice(board.legal_moves())
