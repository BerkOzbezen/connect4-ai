"""Tests for the M8 demo's FastAPI backend (demo/server.py), per the test
list in demo/DESIGN.md. Uses a single module-scoped TestClient so every
agent/the solver is loaded (and cached by demo.agents_registry) at most
once for the whole module.
"""

from __future__ import annotations

import json
import threading

import pytest
from fastapi.testclient import TestClient

from c4.board import WIDTH, Board
from demo import agents_registry
from demo.server import app

ALL_AGENT_IDS = agents_registry.agent_ids()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_state_matches_board_for_several_sequences(client):
    for moves in ["", "3", "33", "3342", "01234"]:
        board = Board.from_moves(moves)
        resp = client.post("/api/state", json={"moves": moves})
        assert resp.status_code == 200
        data = resp.json()
        assert data["legal"] == board.legal_moves()
        assert data["next_player"] == board.current_player
        assert data["result"] is None
        assert data["winning_cells"] is None


def test_state_threats_mover_detects_own_immediate_win(client):
    # X stacks three in col 0 (rows 0,1,2); O plays col 1,2,3 harmlessly in
    # between. X to move: playing col 0 again completes a vertical four.
    moves = "010203"
    board = Board.from_moves(moves)
    assert board.current_player == 1
    assert board.is_winning_move(0)

    resp = client.post("/api/state", json={"moves": moves})
    assert resp.status_code == 200
    threats = resp.json()["threats"]
    assert 0 in threats["mover"]


def test_state_threats_waiting_detects_opponent_immediate_win(client):
    # O gets three in a row at row 0 (cols 0,1,2), open at col 3; X played
    # col 4 (twice) and col 5 in between, never blocking. X to move: X has
    # no immediate win, but O would win immediately at col 3 if given the
    # turn -- exactly the "waiting" (not-to-move) threat set.
    moves = "404152"
    board = Board.from_moves(moves)
    assert board.current_player == 1
    assert board.is_winning_move_for_opponent(3)

    resp = client.post("/api/state", json={"moves": moves})
    assert resp.status_code == 200
    threats = resp.json()["threats"]
    assert 3 in threats["waiting"]


def test_state_threats_empty_on_terminal_board(client):
    moves = "0102030"  # already a finished game (p1 wins), per the test below
    resp = client.post("/api/state", json={"moves": moves})
    assert resp.status_code == 200
    assert resp.json()["threats"] == {"mover": [], "waiting": []}


def test_state_detects_win_and_correct_winning_cells(client):
    # Four in a column: col 0 played by the same player on moves 0,2,4,6.
    moves = "0102030"  # X: 0,0,0,0 (col 0 four times) with O playing 1,2,3 between
    board = Board.from_moves(moves)
    assert board.result() == -1  # the player to move has just lost

    resp = client.post("/api/state", json={"moves": moves})
    assert resp.status_code == 200
    data = resp.json()
    assert data["result"] == "p1"  # X (player 1) made the last move and won
    assert data["legal"] == board.legal_moves()  # engine ignores terminal-ness, matches 1:1
    cells = data["winning_cells"]
    assert cells is not None and len(cells) == 4
    # All four winning cells are column 0, rows 0..3.
    assert sorted(cells) == [[0, 0], [0, 1], [0, 2], [0, 3]]


def test_state_rejects_invalid_moves(client):
    resp = client.post("/api/state", json={"moves": "9"})
    assert resp.status_code == 400
    resp = client.post("/api/state", json={"moves": "x"})
    assert resp.status_code == 400


@pytest.mark.parametrize("agent_id", ALL_AGENT_IDS)
def test_agent_move_returns_legal_move(client, agent_id):
    moves = "3342"
    board = Board.from_moves(moves)
    resp = client.post("/api/agent_move", json={"moves": moves, "agent": agent_id})
    assert resp.status_code == 200
    data = resp.json()
    assert data["move"] in board.legal_moves()
    assert isinstance(data["think_ms"], (int, float))
    assert data["think_ms"] >= 0


@pytest.mark.parametrize("agent_id", ["az_s50", "td_cnn_d1"])
def test_agent_move_finds_immediate_win(client, agent_id):
    # X plays cols 0,1,2 (row 0); O plays col 6 three times (harmless stack).
    # X to move: playing col 3 completes a horizontal four-in-a-row.
    moves = "061626"
    board = Board.from_moves(moves)
    assert board.is_winning_move(3)

    resp = client.post("/api/agent_move", json={"moves": moves, "agent": agent_id})
    assert resp.status_code == 200
    assert resp.json()["move"] == 3


def test_agent_move_analysis_shape_az_mcts(client):
    moves = "3342"
    resp = client.post("/api/agent_move", json={"moves": moves, "agent": "az_s50"})
    analysis = resp.json()["analysis"]
    assert analysis["kind"] == "az_mcts"
    assert len(analysis["visits"]) == WIDTH
    assert len(analysis["q"]) == WIDTH
    assert isinstance(analysis["value"], float)

    board = Board.from_moves(moves)
    legal = set(board.legal_moves())
    for col in range(WIDTH):
        if col in legal:
            assert analysis["q"][col] is not None
        else:
            assert analysis["q"][col] is None


def test_agent_move_analysis_shape_az_raw(client):
    moves = "3342"
    resp = client.post("/api/agent_move", json={"moves": moves, "agent": "az_s0"})
    analysis = resp.json()["analysis"]
    assert analysis["kind"] == "az_raw"
    assert analysis["visits"] is None
    assert len(analysis["q"]) == WIDTH
    assert isinstance(analysis["value"], float)


def test_agent_move_analysis_shape_search(client):
    moves = "3342"
    board = Board.from_moves(moves)
    legal = set(board.legal_moves())
    for agent_id in ["minimax6", "td_linear", "td_cnn_d1", "td_cnn_d3"]:
        resp = client.post("/api/agent_move", json={"moves": moves, "agent": agent_id})
        analysis = resp.json()["analysis"]
        assert analysis["kind"] == "search"
        assert analysis["visits"] is None
        assert len(analysis["q"]) == WIDTH
        assert isinstance(analysis["value"], float)
        for col in range(WIDTH):
            if col not in legal:
                assert analysis["q"][col] is None


def test_agent_move_analysis_shape_minimal(client):
    moves = "3342"
    for agent_id in ["random", "heuristic"]:
        resp = client.post("/api/agent_move", json={"moves": moves, "agent": agent_id})
        analysis = resp.json()["analysis"]
        assert analysis == {"kind": "none", "visits": None, "q": None, "value": None}


def test_agent_move_unknown_agent_404(client):
    resp = client.post("/api/agent_move", json={"moves": "3342", "agent": "nope"})
    assert resp.status_code == 404


def test_agent_move_rejects_finished_game(client):
    moves = "0102030"
    resp = client.post("/api/agent_move", json={"moves": moves, "agent": "random"})
    assert resp.status_code == 400


def test_solver_returns_scores(client):
    resp = client.post("/api/solver", json={"moves": ""})
    if resp.status_code == 503:
        pytest.skip("solver executable not available in this environment")
    data = resp.json()
    assert len(data["scores"]) == WIDTH
    assert 3 in data["best"]  # center column is the known winning first move


def test_log_game_appends_jsonl_line(client, tmp_path, monkeypatch):
    from demo import server

    log_dir = tmp_path / "logs"
    monkeypatch.setattr(server, "LOGS_DIR", log_dir)

    body = {
        "moves": "3342",
        "agents": {"p1": "human", "p2": "az_s200"},
        "result": "p1",
        "per_move": [{"ply": 1, "agent": None, "move": 3, "analysis": None}],
    }
    resp = client.post("/api/log_game", json=body)
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}

    lines = (log_dir / "games.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["moves"] == "3342"
    assert record["result"] == "p1"
    assert "timestamp" in record and record["timestamp"]

    # A second game appends rather than overwriting.
    client.post("/api/log_game", json={**body, "moves": "334201"})
    lines = (log_dir / "games.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_log_game_stores_anonymous_client_id_without_personal_data(client, tmp_path, monkeypatch):
    """M8.6: client_id is an opaque, browser-generated token (see
    demo/static/js/clientId.js) -- it round-trips into games.jsonl, is
    optional (older/no-js clients omit it), and the server never attaches
    anything else identifying (no IP, no headers) to the record."""
    from demo import server

    log_dir = tmp_path / "logs"
    monkeypatch.setattr(server, "LOGS_DIR", log_dir)

    body = {
        "moves": "3342",
        "agents": {"p1": "human", "p2": "az_s200"},
        "result": "p1",
        "per_move": [],
        "client_id": "11111111-1111-1111-1111-111111111111",
    }
    resp = client.post("/api/log_game", json=body)
    assert resp.status_code == 200

    record = json.loads((log_dir / "games.jsonl").read_text(encoding="utf-8").strip())
    assert record["client_id"] == "11111111-1111-1111-1111-111111111111"
    assert "ip" not in record and "remote_addr" not in record

    # Omitting it entirely (e.g. localStorage unavailable) is fine too.
    client.post("/api/log_game", json={**body, "moves": "334201", "client_id": None})
    lines = (log_dir / "games.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[1])["client_id"] is None


def test_concurrent_agent_move_requests_no_race(client):
    """M8.6: once the demo is shared over a tunnel, several players could
    hit the same agent at the same instant. Fire 5 simultaneous requests at
    az_s200 (the agent with real shared mutable state -- an MCTS run on a
    cached, GPU-backed network) on a board with one unambiguous best move
    (an immediate win), so a correct answer is unique and a torn/interleaved
    read of another thread's in-progress search would show up as a wrong or
    inconsistent move. The per-agent threading.Lock added in
    agents_registry.select_move_with_analysis should serialize these."""
    moves = "061626"  # see test_agent_move_finds_immediate_win: col 3 wins now
    agent_id = "az_s200"
    board = Board.from_moves(moves)
    assert board.is_winning_move(3)

    results: list = []
    errors: list = []

    def worker():
        try:
            results.append(client.post("/api/agent_move", json={"moves": moves, "agent": agent_id}))
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors, errors
    assert len(results) == 5
    for resp in results:
        assert resp.status_code == 200
        data = resp.json()
        assert data["move"] == 3
        assert len(data["analysis"]["q"]) == WIDTH


def test_concurrent_solver_requests_no_race(client):
    """Same scenario for the solver: 5 parallel /api/solver calls must not
    interleave on the single c4solver.exe subprocess's stdin/stdout pipe
    (which would otherwise corrupt or mismatch request/response pairs)."""
    moves = "3342"
    results: list = []
    errors: list = []

    def worker():
        try:
            results.append(client.post("/api/solver", json={"moves": moves}))
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors, errors
    assert len(results) == 5
    if any(r.status_code == 503 for r in results):
        pytest.skip("solver executable not available in this environment")
    first = None
    for resp in results:
        assert resp.status_code == 200
        data = resp.json()
        if first is None:
            first = data
        else:
            assert data == first  # identical board -> byte-identical scores every time


def test_solver_unavailable_returns_503(client, monkeypatch):
    from c4.solver import SolverError

    def _raise():
        raise SolverError("solver executable not found")

    monkeypatch.setattr(agents_registry, "get_solver", _raise)
    resp = client.post("/api/solver", json={"moves": ""})
    assert resp.status_code == 503
