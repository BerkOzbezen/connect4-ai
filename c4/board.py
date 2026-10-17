"""Bitboard-based Connect Four game engine (Pascal Pons style).

Representation
--------------
The board has WIDTH=7 columns and HEIGHT=6 rows. Each column uses
HEIGHT + 1 = 7 bits: the lowest HEIGHT bits are playable cells (bit 0 =
bottom row) and the top bit is an unused "sentinel" bit that lets win
detection and move generation use simple bit-shift arithmetic without
ever spilling bits from one column into the next.

Two 64-bit integers describe a position:
  - ``mask``: bit set for every cell that is occupied (by either player).
  - ``position``: bit set for every cell occupied by the player *to move*.

``position`` is always a subset of ``mask``. The opponent's stones are
``mask ^ position``.

Perspective convention
-----------------------
Everything in this module (and the rest of the project) follows the
negamax convention: values are reported from the perspective of the
player whose turn it is. ``Board.result()`` returns -1 if the opponent
just won (on their last move), 0 for a draw, and None if the game is
not over yet. There is no "+1" case from ``result()`` because a player
can never move into a position where they themselves have already won.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

WIDTH = 7
HEIGHT = 6
H1 = HEIGHT + 1  # bits per column, including the sentinel bit

# Bit for the bottom cell of each column, e.g. BOTTOM_MASK_COL[0] = bit 0.
BOTTOM_MASK_COL = [1 << (col * H1) for col in range(WIDTH)]
# Sum of all bottom-cell bits.
BOTTOM_MASK = sum(BOTTOM_MASK_COL)
# All playable cells (excludes sentinel bits).
BOARD_MASK = BOTTOM_MASK * ((1 << HEIGHT) - 1)
# The top playable cell of each column; used to test if a column is full.
TOP_MASK_COL = [(1 << (HEIGHT - 1)) << (col * H1) for col in range(WIDTH)]
# All HEIGHT playable bits of each column (excludes the sentinel bit).
COLUMN_MASK = [((1 << HEIGHT) - 1) << (col * H1) for col in range(WIDTH)]


def _generate_windows() -> list[int]:
    """Every 4-cell "line" (window) that could become a win, as a bitmask."""
    windows = []
    # horizontal
    for row in range(HEIGHT):
        for col in range(WIDTH - 3):
            windows.append(sum(1 << ((col + k) * H1 + row) for k in range(4)))
    # vertical
    for col in range(WIDTH):
        for row in range(HEIGHT - 3):
            windows.append(sum(1 << (col * H1 + row + k) for k in range(4)))
    # diagonal "/" (up-right)
    for col in range(WIDTH - 3):
        for row in range(HEIGHT - 3):
            windows.append(sum(1 << ((col + k) * H1 + row + k) for k in range(4)))
    # diagonal "\" (down-right)
    for col in range(WIDTH - 3):
        for row in range(3, HEIGHT):
            windows.append(sum(1 << ((col + k) * H1 + row - k) for k in range(4)))
    return windows


# All 69 four-in-a-row windows on a 7x6 board, as bitmasks. Shared by every
# feature/evaluation function that scans "lines" (MinimaxAgent's hand-written
# eval, the linear TD net's features, ...).
WINDOWS = _generate_windows()
assert len(WINDOWS) == 69  # known total number of 4-in-a-row windows on 7x6


def _alignment(pos: int) -> bool:
    """True if the bitboard ``pos`` contains four connected stones.

    Uses bit-shift tricks (no python-level loop over cells): for each of
    the four directions, AND the bitboard with itself shifted by one step
    twice; a surviving bit means four in a row exist somewhere along that
    direction.
    """
    # vertical (shift 1)
    m = pos & (pos >> 1)
    if m & (m >> 2):
        return True
    # horizontal (shift H1)
    m = pos & (pos >> H1)
    if m & (m >> (2 * H1)):
        return True
    # diagonal "/" (shift H1 - 1)
    m = pos & (pos >> (H1 - 1))
    if m & (m >> (2 * (H1 - 1))):
        return True
    # diagonal "\" (shift H1 + 1)
    m = pos & (pos >> (H1 + 1))
    if m & (m >> (2 * (H1 + 1))):
        return True
    return False


def _parse_moves(seq: Union[str, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(seq, str):
        return tuple(int(ch) for ch in seq)
    return tuple(int(c) for c in seq)


@dataclass(frozen=True, slots=True)
class Board:
    """An immutable Connect Four position.

    ``play(col)`` returns a *new* Board; it never mutates ``self``.
    """

    position: int
    mask: int
    num_moves: int
    moves: Tuple[int, ...]

    # -- construction -----------------------------------------------

    @staticmethod
    def empty() -> "Board":
        return Board(0, 0, 0, ())

    @staticmethod
    def from_moves(seq: Union[str, Sequence[int]]) -> "Board":
        """Build a board by replaying a sequence of 0-based column indices.

        ``seq`` may be a string like ``"3342"`` or a list like ``[3, 3, 4, 2]``.
        """
        board = Board.empty()
        for col in _parse_moves(seq):
            board = board.play(col)
        return board

    # -- basic queries -------------------------------------------------

    @property
    def current_player(self) -> int:
        """1 for the first player, 2 for the second."""
        return 1 if self.num_moves % 2 == 0 else 2

    def can_play(self, col: int) -> bool:
        return (self.mask & TOP_MASK_COL[col]) == 0

    def legal_moves(self) -> list[int]:
        return [col for col in range(WIDTH) if self.can_play(col)]

    def _move_bit(self, col: int) -> int:
        """Bit of the next free cell in ``col`` (column must not be full)."""
        return (self.mask + BOTTOM_MASK_COL[col]) & COLUMN_MASK[col]

    # -- moves -----------------------------------------------------------

    def is_winning_move(self, col: int) -> bool:
        """Would playing ``col`` right now give the player to move 4 in a row?"""
        if not self.can_play(col):
            raise ValueError(f"column {col} is full")
        candidate = self.position | self._move_bit(col)
        return _alignment(candidate)

    def is_winning_move_for_opponent(self, col: int) -> bool:
        """Would playing ``col`` win for the *opponent*, if it were their turn?

        Used to detect "must-block" threats: columns the opponent would win
        by playing next, before the player to move has moved again.
        """
        if not self.can_play(col):
            raise ValueError(f"column {col} is full")
        opponent_position = self.mask ^ self.position
        candidate = opponent_position | self._move_bit(col)
        return _alignment(candidate)

    def play(self, col: int) -> "Board":
        if not self.can_play(col):
            raise ValueError(f"column {col} is full")
        move = self._move_bit(col)
        new_mask = self.mask | move
        new_position = self.position ^ self.mask  # becomes the mover-to-be's stones
        return Board(new_position, new_mask, self.num_moves + 1, self.moves + (col,))

    # -- terminal state ----------------------------------------------------

    def result(self) -> Optional[int]:
        """Result from the perspective of the player to move.

        -1  : the opponent completed a line on their last move (i.e. the
              player to move has already lost).
         0  : the board is full with no winner (draw).
        None: the game is not over.
        """
        opponent_position = self.mask ^ self.position
        if _alignment(opponent_position):
            return -1
        if self.num_moves == WIDTH * HEIGHT:
            return 0
        return None

    def is_terminal(self) -> bool:
        return self.result() is not None

    # -- misc --------------------------------------------------------------

    def key(self) -> int:
        """Unique integer key for this position, for transposition tables.

        ``position`` is always a subset of ``mask``, so ``position + mask``
        is an injective encoding of the pair.
        """
        return self.position + self.mask

    def mirror(self) -> "Board":
        """Horizontally mirrored board (column c <-> WIDTH - 1 - c)."""
        new_position = 0
        new_mask = 0
        col_bits = (1 << H1) - 1
        for col in range(WIDTH):
            mcol = WIDTH - 1 - col
            shift_in = col * H1
            shift_out = mcol * H1
            new_position |= ((self.position >> shift_in) & col_bits) << shift_out
            new_mask |= ((self.mask >> shift_in) & col_bits) << shift_out
        mirrored_moves = tuple(WIDTH - 1 - col for col in self.moves)
        return Board(new_position, new_mask, self.num_moves, mirrored_moves)

    def to_planes(self) -> np.ndarray:
        """(2, HEIGHT, WIDTH) float32 array: [mover's stones, opponent's stones].

        Row 0 is the bottom row.
        """
        planes = np.zeros((2, HEIGHT, WIDTH), dtype=np.float32)
        opponent_position = self.mask ^ self.position
        for col in range(WIDTH):
            base = col * H1
            for row in range(HEIGHT):
                bit = 1 << (base + row)
                if self.position & bit:
                    planes[0, row, col] = 1.0
                elif opponent_position & bit:
                    planes[1, row, col] = 1.0
        return planes

    def __str__(self) -> str:
        opponent_position = self.mask ^ self.position
        if self.current_player == 1:
            p1_bits, p2_bits = self.position, opponent_position
        else:
            p1_bits, p2_bits = opponent_position, self.position
        lines = []
        for row in range(HEIGHT - 1, -1, -1):
            chars = []
            for col in range(WIDTH):
                bit = 1 << (col * H1 + row)
                if p1_bits & bit:
                    chars.append("X")
                elif p2_bits & bit:
                    chars.append("O")
                else:
                    chars.append(".")
            lines.append(" ".join(chars))
        return "\n".join(lines)
