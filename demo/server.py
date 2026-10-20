"""FastAPI backend for the M8 3D demo: serves the static frontend and the
small stateless API described in demo/DESIGN.md. Every endpoint replays the
full move history it is given -- the server itself holds no game state.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from c4.board import H1, HEIGHT, WIDTH, Board, WINDOWS  # noqa: E402
from c4.solver import SolverError  # noqa: E402

from demo import agents_registry  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Connect Four Demo", docs_url=None, redoc_url=None, openapi_url=None)


class StateRequest(BaseModel):
    moves: str = ""


class AgentMoveRequest(BaseModel):
    moves: str = ""
    agent: str


class SolverRequest(BaseModel):
    moves: str = ""


class MoveLogEntry(BaseModel):
    ply: int
    agent: Optional[str] = None
    move: int
    analysis: Optional[dict[str, Any]] = None


class GameLogRequest(BaseModel):
    moves: str
    agents: dict[str, Any]
    result: str
    timestamp: Optional[str] = None
    per_move: list[MoveLogEntry] = []
    # M8.6: anonymous, browser-generated id (see demo/static/js/clientId.js)
    # so games.jsonl can group a player's games across one session without
    # storing IP addresses or any other personal data.
    client_id: Optional[str] = None


def _parse_moves(moves: str) -> Board:
    """Replay a 0-based column-digit string into a Board, raising
    ValueError for anything that isn't a legal game (bad char, out-of-range
    column, full column, or a move played after the game already ended)."""
    board = Board.empty()
    for ch in moves:
        if not ch.isdigit():
            raise ValueError(f"invalid move character: {ch!r}")
        col = int(ch)
        if col >= WIDTH:
            raise ValueError(f"invalid column: {col}")
        if board.is_terminal():
            raise ValueError("game already finished before move sequence ends")
        if not board.can_play(col):
            raise ValueError(f"column {col} is full")
        board = board.play(col)
    return board


def _winning_cells(board: Board) -> Optional[list[list[int]]]:
    """[[col, row], ...] (4 cells) of the line that just won, or None if the
    position isn't a win (not terminal, or a draw)."""
    if board.result() != -1:
        return None
    winner_bits = board.mask ^ board.position  # the side that is NOT to move
    for window in WINDOWS:
        if (winner_bits & window) == window:
            cells = []
            for col in range(WIDTH):
                for row in range(HEIGHT):
                    bit = 1 << (col * H1 + row)
                    if window & bit:
                        cells.append([col, row])
            return cells
    return None  # pragma: no cover - unreachable if result() == -1 is correct


def _threats(board: Board) -> dict:
    """Immediate-win columns for the character reaction system (M8.4):
    ``mover`` = legal columns where the player to move would win right now;
    ``waiting`` = legal columns where the player NOT to move would win if it
    were their turn. Empty on a terminal board (no "next move" to react to).
    """
    if board.is_terminal():
        return {"mover": [], "waiting": []}
    legal = board.legal_moves()
    return {
        "mover": [col for col in legal if board.is_winning_move(col)],
        "waiting": [col for col in legal if board.is_winning_move_for_opponent(col)],
    }


def _result_str(board: Board) -> Optional[str]:
    result = board.result()
    if result is None:
        return None
    if result == 0:
        return "draw"
    # result == -1: the player NOT to move just won.
    winner = 2 if board.current_player == 1 else 1
    return f"p{winner}"


@app.get("/api/agents")
def api_agents():
    return agents_registry.list_agents()


@app.post("/api/state")
def api_state(req: StateRequest):
    try:
        board = _parse_moves(req.moves)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "legal": board.legal_moves(),
        "next_player": board.current_player,
        "result": _result_str(board),
        "winning_cells": _winning_cells(board),
        "threats": _threats(board),
    }


@app.post("/api/agent_move")
def api_agent_move(req: AgentMoveRequest):
    try:
        board = _parse_moves(req.moves)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if board.is_terminal():
        raise HTTPException(status_code=400, detail="game already finished")
    if req.agent not in agents_registry.agent_ids():
        raise HTTPException(status_code=404, detail=f"unknown agent: {req.agent!r}")

    move, think_ms, analysis = agents_registry.select_move_with_analysis(req.agent, board)
    return {"move": move, "think_ms": think_ms, "analysis": analysis}


@app.post("/api/solver")
def api_solver(req: SolverRequest):
    try:
        board = _parse_moves(req.moves)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if board.is_terminal():
        return {"scores": [None] * WIDTH, "best": []}
    try:
        scores, best = agents_registry.solver_analysis(board)
    except SolverError:
        raise HTTPException(status_code=503, detail="solver not available")
    return {"scores": scores, "best": best}


LOGS_DIR = Path(__file__).resolve().parent / "logs"


@app.post("/api/log_game")
def api_log_game(req: GameLogRequest):
    """Appends one finished game as a JSON line to demo/logs/games.jsonl
    (M8.5 "Oyun kaydı"). The frontend accumulates `per_move` itself as the
    game is played (it already sees every /api/agent_move response) and
    POSTs the whole record once, at game end."""
    record = req.model_dump()
    if not record.get("timestamp"):
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with (LOGS_DIR / "games.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"ok": True}


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
