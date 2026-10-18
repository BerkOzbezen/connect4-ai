"""Threat / parity analysis (classic Connect Four "odd/even threat" theory).

A "threat" for a player is an empty cell where placing that player's stone
would complete a four-in-a-row, using only that player's *currently placed*
stones -- the cell need not be immediately playable (there can be empty
cells below it). Rows are numbered 1-based from the bottom (row 1 = the
bottom row, matching ``Board.to_planes()``'s "row 0 = bottom" convention
shifted by one); a threat is "odd" or "even" by that 1-based row number.

Classical theory: with perfect play, an *odd* threat (reachable on an odd
move count) tends to favor the first player, an *even* threat the second
player, because of how the forced filling of columns alternates turns.
"""

from __future__ import annotations

from c4.board import H1, HEIGHT, WIDTH, Board, WINDOWS


def _bit_to_row_col(bit: int) -> tuple[int, int]:
    idx = bit.bit_length() - 1
    col, row = divmod(idx, H1)
    return row, col


def find_threats(board: Board, player: int) -> list[tuple[int, int]]:
    """Sorted list of (row, col), both 0-based, of every empty cell where
    ``player`` (1 or 2) would complete a four-in-a-row by placing a stone
    there. Independent of whose turn it actually is."""
    if player not in (1, 2):
        raise ValueError(f"player must be 1 or 2, got {player!r}")
    player_bits = board.position if player == board.current_player else (board.mask ^ board.position)

    threats: set[tuple[int, int]] = set()
    for window in WINDOWS:
        in_window = player_bits & window
        if in_window.bit_count() == 3:
            remaining = window & ~in_window
            if remaining & board.mask == 0:  # the 4th cell of this window is empty -> a real threat
                threats.add(_bit_to_row_col(remaining))
    return sorted(threats)


def threat_parity(board: Board, player: int) -> dict[str, bool]:
    """{"odd": .., "even": .., "any": ..} -- does ``player`` have a threat
    whose 1-based row is odd / even / either, at all?"""
    threats = find_threats(board, player)
    has_odd = any((row + 1) % 2 == 1 for row, _col in threats)
    has_even = any((row + 1) % 2 == 0 for row, _col in threats)
    return {"odd": has_odd, "even": has_even, "any": bool(threats)}


def classify_position(board: Board) -> dict[str, bool]:
    """All parity flags for both players at once, flattened for easy
    grouping/tabulation: p1_odd, p1_even, p1_any, p2_odd, p2_even, p2_any,
    no_threat (true iff neither player has any threat at all)."""
    p1 = threat_parity(board, 1)
    p2 = threat_parity(board, 2)
    return {
        "p1_odd": p1["odd"],
        "p1_even": p1["even"],
        "p1_any": p1["any"],
        "p2_odd": p2["odd"],
        "p2_even": p2["even"],
        "p2_any": p2["any"],
        "no_threat": not p1["any"] and not p2["any"],
    }
