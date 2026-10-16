"""Common interface implemented by every Connect Four agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from c4.board import Board


class Agent(ABC):
    name: str = "agent"

    @abstractmethod
    def select_move(self, board: Board) -> int:
        """Return the 0-based column to play in ``board``."""

    def move_scores(self, board: Board) -> Optional[dict[int, float]]:
        """Optional: per-column scores the agent used to decide (for analysis)."""
        return None
