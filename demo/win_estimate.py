"""Pure win-probability computation for the M8 demo's "kazanma tahmini"
indicator (M8.5 fix). Used by both ``scripts/analyze_win_estimate.py`` and
``tests/test_win_estimate.py``; the browser side has a numerically-identical
copy in ``demo/static/js/winprob.js`` (no shared runtime between Python and
the browser, so it is kept in sync by hand -- see the comment at the top of
that file).

Background (M8.5 bug report): the indicator used to show the agent's RAW
network value (AZAgent.analyze()'s ``value`` field), which is the value head
output BEFORE any MCTS search corrects it -- outside the network's training
distribution (e.g. against a near-optimal opponent) this can be badly wrong
even while the position is a proven loss. The fix is to primarily show the
SEARCH result (the visit-weighted root Q, which is what the tree's own
simulations actually concluded), with the raw network value demoted to a
small secondary "Sezgi" (intuition) line.
"""

from __future__ import annotations

from typing import Optional


def compute_win_pct(analysis: dict, selected_move: Optional[int]) -> Optional[dict]:
    """{"primary_pct": int, "secondary_pct": int|None}, from the perspective
    of whichever player ``analysis`` was computed for (the project's
    negamax convention: analyze()/move_scores() always evaluate relative to
    the player to move at that board, regardless of "color" -- this function
    has no notion of player identity at all, it just trusts that
    convention). None if there is nothing to show (``kind == "none"``, or a
    degenerate analysis with no usable numbers).
    """
    kind = analysis.get("kind")

    if kind == "az_mcts":
        visits = analysis["visits"]
        q = analysis["q"]
        pairs = [(q[c], visits[c]) for c in range(len(visits)) if q[c] is not None and visits[c]]
        total_n = sum(n for _, n in pairs)
        if total_n == 0:
            return None
        search_value = sum(qc * n for qc, n in pairs) / total_n
        value = analysis.get("value")
        return {
            "primary_pct": _to_pct(search_value),
            "secondary_pct": _to_pct(value) if value is not None else None,
        }

    if kind == "az_raw":
        # sims=0: no tree was built, so there is no search result at all --
        # the raw network value is the only number available, shown as the
        # primary (not secondary) figure.
        value = analysis.get("value")
        if value is None:
            return None
        return {"primary_pct": _to_pct(value), "secondary_pct": None}

    if kind == "search":
        # TD (with its own fixed-depth negamax search) / minimax: q is
        # already a searched evaluation, not a raw heuristic -- use the
        # SELECTED move's own q directly, no secondary line.
        if selected_move is None:
            return None
        q = analysis["q"][selected_move]
        if q is None:
            return None
        return {"primary_pct": _to_pct(q), "secondary_pct": None}

    return None


def lock_result_pct(result: str, analyzed_is_p1: bool) -> int:
    """The indicator's value once the game is over: winner=100, loser=0,
    draw=50, from the analyzed player's own perspective. ``result`` is
    "draw" | "p1" | "p2" (demo/server.py's ``_result_str`` shape)."""
    if result == "draw":
        return 50
    winner_is_analyzed = (result == "p1") == analyzed_is_p1
    return 100 if winner_is_analyzed else 0


def _to_pct(v: float) -> int:
    v = max(-1.0, min(1.0, v))
    return round(((v + 1) / 2) * 100)
