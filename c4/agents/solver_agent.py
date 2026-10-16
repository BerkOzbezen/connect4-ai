"""Perfect-play agent backed by the Pascal Pons solver."""

from __future__ import annotations

import random
from typing import Optional

from c4.agents.base import Agent
from c4.board import Board
from c4.solver import Solver


class SolverAgent(Agent):
    """Plays uniformly at random among the solver's best moves.

    Takes an already-started ``Solver`` instance rather than owning one, so
    the persistent solver subprocess can be shared across agents/games.
    """

    name = "solver"

    def __init__(self, solver: Solver, seed: Optional[int] = None, name: Optional[str] = None) -> None:
        self.solver = solver
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name

    def select_move(self, board: Board) -> int:
        return self.rng.choice(self.solver.best_moves(board))

    def move_scores(self, board: Board) -> dict[int, float]:
        return {col: float(s) for col, s in self.solver.analyze(board).items() if s is not None}
