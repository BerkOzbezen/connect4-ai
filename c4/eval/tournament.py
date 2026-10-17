"""Agent-vs-agent games and round-robin matches."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from c4.agents.base import Agent
from c4.board import WIDTH, Board


@dataclass
class GameResult:
    first_player: str  # name of the agent that moved first
    second_player: str
    winner: Optional[str]  # name of the winning agent, or None for a draw
    winner_seat: Optional[int]  # 1/2 (which seat won), or None for a draw
    num_moves: int
    opening: tuple  # 0-based columns played before either agent moved


def play_game(agent1: Agent, agent2: Agent, opening: Optional[list[int]] = None) -> GameResult:
    """Play one game: ``agent1`` moves first. ``opening`` (0-based columns,
    if given) is applied before either agent is asked to move."""
    opening = list(opening or [])
    board = Board.empty()
    for col in opening:
        board = board.play(col)

    agents = {1: agent1, 2: agent2}
    while not board.is_terminal():
        mover = agents[board.current_player]
        board = board.play(mover.select_move(board))

    result = board.result()  # perspective of the player to move (loser or drawer)
    if result == 0:
        winner_seat = None
    else:
        winner_seat = 2 if board.current_player == 1 else 1
    winner = None if winner_seat is None else agents[winner_seat].name

    return GameResult(
        first_player=agent1.name,
        second_player=agent2.name,
        winner=winner,
        winner_seat=winner_seat,
        num_moves=board.num_moves,
        opening=tuple(opening),
    )


def play_match(agent1: Agent, agent2: Agent, n_games: int, seed: int = 0) -> list[GameResult]:
    """Play a match of ``n_games`` games total between ``agent1`` and
    ``agent2``.

    To avoid deterministic agents replaying the identical game, each game
    starts from a random 2-move opening; every opening is played exactly
    twice, with colors swapped (so both agents move first equally often).
    """
    rng = random.Random(seed)
    results: list[GameResult] = []
    n_pairs = (n_games + 1) // 2
    for _ in range(n_pairs):
        opening = [rng.randrange(WIDTH), rng.randrange(WIDTH)]
        results.append(play_game(agent1, agent2, opening))
        results.append(play_game(agent2, agent1, opening))
    return results[:n_games]


def tally_results(results: list[GameResult], agent_name: str) -> tuple[int, int, int]:
    """(wins, draws, losses) for ``agent_name`` across ``results``.

    Determined by seat (first/second player + ``winner_seat``), not by
    comparing ``winner`` to ``agent_name`` -- within one GameResult,
    first_player and second_player are always two distinct agents, so
    matching ``agent_name`` against whichever side it actually played is
    safe. (This still assumes ``agent_name`` is not itself used by *both*
    sides of the same match -- see vs_solver for that self-play case,
    which bypasses names entirely.)
    """
    wins = draws = losses = 0
    for r in results:
        if r.winner_seat is None:
            draws += 1
        elif (r.first_player == agent_name and r.winner_seat == 1) or (
            r.second_player == agent_name and r.winner_seat == 2
        ):
            wins += 1
        else:
            losses += 1
    return wins, draws, losses


def vs_solver(agent: Agent, solver_agent: Agent, n: int) -> dict:
    """Play ``agent`` against ``solver_agent`` from the empty board (no
    opening), ``n`` games as the first player and ``n`` as the second.

    Theoretically: a perfect first player wins Connect Four, so a perfect
    agent should never lose as player 1; a perfect agent can never beat a
    perfect solver as player 2 either (it should always draw-or-lose
    exactly as the solver forces).

    Outcomes are read off ``GameResult.winner_seat`` (1/2/None), never by
    comparing ``winner`` names: ``agent`` and ``solver_agent`` can be two
    instances that happen to share a name (e.g. evaluating the solver
    against itself), in which case comparing names can't tell the two
    apart and silently misattributes every decisive game to whichever
    side the comparison happens to match.
    """
    stats = {
        "as_first": {"win": 0, "draw": 0, "loss": 0},
        "as_second": {"win": 0, "draw": 0, "loss": 0},
    }
    for _ in range(n):
        r = play_game(agent, solver_agent)  # agent is seat 1
        if r.winner_seat is None:
            stats["as_first"]["draw"] += 1
        elif r.winner_seat == 1:
            stats["as_first"]["win"] += 1
        else:
            stats["as_first"]["loss"] += 1
    for _ in range(n):
        r = play_game(solver_agent, agent)  # agent is seat 2
        if r.winner_seat is None:
            stats["as_second"]["draw"] += 1
        elif r.winner_seat == 2:
            stats["as_second"]["win"] += 1
        else:
            stats["as_second"]["loss"] += 1
    return stats
