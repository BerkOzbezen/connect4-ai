"""Lazy-loaded, process-wide cache of every agent + the solver used by the
M8 demo server (see demo/DESIGN.md "API" section for the contract this
module serves).

Agents and the solver subprocess are expensive to construct (checkpoint
loading + device transfer; spawning c4solver.exe), so each is built at most
once, the first time it is actually requested, and kept alive for the rest
of the server process's lifetime.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from c4.agents.az.agent import AZAgent
from c4.agents.base import Agent
from c4.agents.heuristic_agent import HeuristicAgent
from c4.agents.minimax_agent import MinimaxAgent
from c4.agents.random_agent import RandomAgent
from c4.agents.td_agent import TDAgent
from c4.board import WIDTH, Board
from c4.eval.checkpoints import latest_checkpoint
from c4.solver import Solver, SolverError

logger = logging.getLogger("demo")

REPO_ROOT = Path(__file__).resolve().parent.parent

# -- agent catalogue --------------------------------------------------------
#
# id -> (name_tr, description_tr, stars 1-5, kind, builder).
# Builders are only called once, on first use (see get_agent()).

AgentBuilder = Callable[[], Agent]


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_random() -> Agent:
    return RandomAgent(name="random")


def _build_heuristic() -> Agent:
    return HeuristicAgent(name="heuristic")


def _build_minimax6() -> Agent:
    return MinimaxAgent(depth=6, name="minimax6")


def _build_td_linear() -> Agent:
    return TDAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "td_linear_run1"), depth=1, device=_device(), name="td_linear"
    )


def _build_td_cnn_d1() -> Agent:
    return TDAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "td_cnn_run1"), depth=1, device=_device(), name="td_cnn_d1"
    )


def _build_td_cnn_d3() -> Agent:
    return TDAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "td_cnn_run1"), depth=3, device=_device(), name="td_cnn_d3"
    )


def _build_az_s0() -> Agent:
    return AZAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "az_run2_long"), sims=0, device=_device(), name="az_s0"
    )


def _build_az_s50() -> Agent:
    return AZAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "az_run2_long"), sims=50, device=_device(), name="az_s50"
    )


def _build_az_s200() -> Agent:
    return AZAgent.from_checkpoint(
        latest_checkpoint(REPO_ROOT / "runs" / "az_run2_long"), sims=200, device=_device(), name="az_s200"
    )


_CATALOGUE: dict[str, dict] = {
    "random": {
        "name_tr": "Rastgele",
        "description_tr": "Hamleleri tamamen rastgele seçer.",
        "stars": 1,
        "kind": "baseline",
        "builder": _build_random,
    },
    "heuristic": {
        "name_tr": "Kural Tabanlı",
        "description_tr": "Kazanan hamleyi oynar, kaybettirecek hamleyi engeller, merkezi tercih eder.",
        "stars": 2,
        "kind": "baseline",
        "builder": _build_heuristic,
    },
    "minimax6": {
        "name_tr": "Minimax-6",
        "description_tr": "6 hamle ileriye bakan minimax + alpha-beta arama.",
        "stars": 3,
        "kind": "baseline",
        "builder": _build_minimax6,
    },
    "td_linear": {
        "name_tr": "TD-Lineer",
        "description_tr": "Sıfırdan self-play ile öğrenilmiş, basit doğrusal bir değerlendirme fonksiyonu.",
        "stars": 2,
        "kind": "td",
        "builder": _build_td_linear,
    },
    "td_cnn_d1": {
        "name_tr": "TD-CNN",
        "description_tr": "Sıfırdan self-play ile öğrenilmiş bir CNN değerlendirme ağı (arama yok).",
        "stars": 3,
        "kind": "td",
        "builder": _build_td_cnn_d1,
    },
    "td_cnn_d3": {
        "name_tr": "TD-CNN + Arama",
        "description_tr": "Aynı CNN ağı, 3 hamle ileriye bakan arama ile birlikte.",
        "stars": 4,
        "kind": "td",
        "builder": _build_td_cnn_d3,
    },
    "az_s0": {
        "name_tr": "AlphaZero (sezgi)",
        "description_tr": "AlphaZero-lite ağının çıkardığı sezgiyle, hiç arama yapmadan oynar.",
        "stars": 3,
        "kind": "az",
        "builder": _build_az_s0,
    },
    "az_s50": {
        "name_tr": "AlphaZero-50",
        "description_tr": "AlphaZero-lite: ağ + 50 simülasyonluk MCTS araması.",
        "stars": 4,
        "kind": "az",
        "builder": _build_az_s50,
    },
    "az_s200": {
        "name_tr": "AlphaZero-200 (usta)",
        "description_tr": "AlphaZero-lite: ağ + 200 simülasyonluk MCTS araması. En güçlü ajanımız.",
        "stars": 5,
        "kind": "az",
        "builder": _build_az_s200,
    },
}

_cache: dict[str, Agent] = {}
_load_times_ms: dict[str, float] = {}

# M8.6: with the demo shared over a tunnel, 3-5 players can hit the same
# agent (or the single solver subprocess) at once. One lock per agent id
# (created upfront, since _CATALOGUE is static -- no race on lock creation
# itself) serializes concurrent use of that agent's internal state (an
# AZAgent's MCTS run, a lazily-built checkpoint) without blocking players
# using a *different* agent. The solver gets its own lock since it's a
# single persistent subprocess shared by every caller regardless of agent.
_locks: dict[str, threading.Lock] = {agent_id: threading.Lock() for agent_id in _CATALOGUE}
_solver_lock = threading.Lock()


def list_agents() -> list[dict]:
    """[{id, name_tr, description_tr, stars, kind}] for GET /api/agents."""
    return [
        {
            "id": agent_id,
            "name_tr": info["name_tr"],
            "description_tr": info["description_tr"],
            "stars": info["stars"],
            "kind": info["kind"],
        }
        for agent_id, info in _CATALOGUE.items()
    ]


def agent_ids() -> list[str]:
    return list(_CATALOGUE.keys())


def get_agent(agent_id: str) -> Agent:
    """Build (if needed) and return the cached agent for ``agent_id``."""
    if agent_id not in _CATALOGUE:
        raise KeyError(f"unknown agent id: {agent_id!r}")
    agent = _cache.get(agent_id)
    if agent is not None:
        return agent

    t0 = time.perf_counter()
    agent = _CATALOGUE[agent_id]["builder"]()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    _cache[agent_id] = agent
    _load_times_ms[agent_id] = elapsed_ms
    logger.info("agent %r loaded in %.1f ms", agent_id, elapsed_ms)
    return agent


def load_times_ms() -> dict[str, float]:
    """{agent_id: load_time_ms} for every agent loaded so far this process."""
    return dict(_load_times_ms)


def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    """Scale ``scores`` so the largest-magnitude entry becomes +-1.0, for a
    display-friendly, agent-agnostic notion of "q" regardless of the raw
    evaluation function's scale (minimax's hand-written eval is unbounded;
    TD's learned V is already in [-1, 1])."""
    if not scores:
        return {}
    max_abs = max(abs(v) for v in scores.values())
    if max_abs == 0:
        return {col: 0.0 for col in scores}
    return {col: v / max_abs for col, v in scores.items()}


def select_move_with_analysis(agent_id: str, board: Board) -> tuple[int, float, dict]:
    """Run ``agent_id`` on ``board``; return (move, think_ms, analysis) where
    analysis matches the shape documented in demo/DESIGN.md's API section.

    M8.5 perf fix: the original version called ``agent.select_move(board)``
    (one full search) and then a *second*, fully independent search for the
    analysis (``agent.analyze()``/``agent.move_scores()``) -- measured via
    the demo speed investigation, this doubled every agent's think_ms for no
    benefit (both searches are deterministic from the same board, so the
    second one just redoes identical work). Each branch below now runs the
    search exactly once and derives the selected move from that single
    result instead.
    """
    with _locks[agent_id]:
        agent = get_agent(agent_id)
        t0 = time.perf_counter()

        if isinstance(agent, AZAgent):
            info = agent.analyze(board)
            think_ms = (time.perf_counter() - t0) * 1000
            if info["visits"] is not None:
                move = max(range(WIDTH), key=lambda c: info["visits"][c])
            else:
                legal = board.legal_moves()
                move = max(legal, key=lambda c: info["q"][c])
            kind = "az_mcts" if agent.sims > 0 else "az_raw"
            analysis = {"kind": kind, "visits": info["visits"], "q": info["q"], "value": info["value"]}
        elif isinstance(agent, (TDAgent, MinimaxAgent)):
            raw_scores = agent.move_scores(board)
            think_ms = (time.perf_counter() - t0) * 1000
            move = max(raw_scores, key=raw_scores.get)
            legal = set(board.legal_moves())
            normalized = _normalize_scores(raw_scores)
            q = [normalized.get(col) if col in legal else None for col in range(WIDTH)]
            value = max(normalized.values()) if normalized else None
            analysis = {"kind": "search", "visits": None, "q": q, "value": value}
        else:
            move = agent.select_move(board)
            think_ms = (time.perf_counter() - t0) * 1000
            analysis = {"kind": "none", "visits": None, "q": None, "value": None}

    return move, think_ms, analysis


# -- solver -------------------------------------------------------------

_solver: Optional[Solver] = None
_solver_unavailable = False


def get_solver() -> Solver:
    """Lazily start and cache the single persistent solver subprocess.

    Raises ``SolverError`` if the solver executable is missing; callers
    should turn that into a 503 (see demo/DESIGN.md: "solver bulunamazsa
    503 ve arayüz ipucunu gizler").
    """
    global _solver, _solver_unavailable
    if _solver_unavailable:
        raise SolverError("solver executable not found")
    if _solver is None:
        solver = Solver()
        try:
            solver.start()
        except SolverError:
            _solver_unavailable = True
            raise
        _solver = solver
    return _solver


def solver_analysis(board: Board) -> tuple[list[Optional[int]], list[int]]:
    """(scores, best_moves) for ``board``, serialized through
    ``_solver_lock`` so two concurrent players can't interleave writes/reads
    on the single solver subprocess's stdin/stdout pipe."""
    with _solver_lock:
        solver = get_solver()
        scores = solver.analyze(board)
        best = solver.best_moves(board)
        return [scores[col] for col in range(WIDTH)], best
