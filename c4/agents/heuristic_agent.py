"""Rule-based agent: no search, just a fixed priority of tactical checks."""

from __future__ import annotations

import random
from typing import Optional

from c4.agents.base import Agent
from c4.board import WIDTH, Board

# Center columns are worth more: easier to build multiple threats through them.
_CENTER_WEIGHTS = [3, 4, 5, 7, 5, 4, 3]
assert len(_CENTER_WEIGHTS) == WIDTH


class HeuristicAgent(Agent):
    """Priority order:
    1. Play a move that wins immediately.
    2. Otherwise, block a column the opponent would win in next.
    3. Otherwise, avoid moves that hand the opponent an immediate win right
       on top of our stone (playing under an opponent's winning cell).
    4. Among what's left, prefer columns closer to the center; ties broken
       by the seeded RNG.
    """

    name = "heuristic"

    def __init__(self, seed: Optional[int] = None, name: Optional[str] = None) -> None:
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name

    def select_move(self, board: Board) -> int:
        legal = board.legal_moves()

        winning = [col for col in legal if board.is_winning_move(col)]
        if winning:
            return self.rng.choice(winning)

        blocking = [col for col in legal if board.is_winning_move_for_opponent(col)]
        if blocking:
            return self.rng.choice(blocking)

        safe = []
        for col in legal:
            child = board.play(col)
            hands_opponent_win = child.can_play(col) and child.is_winning_move(col)
            if not hands_opponent_win:
                safe.append(col)
        candidates = safe if safe else legal

        best_weight = max(_CENTER_WEIGHTS[col] for col in candidates)
        best = [col for col in candidates if _CENTER_WEIGHTS[col] == best_weight]
        return self.rng.choice(best)
