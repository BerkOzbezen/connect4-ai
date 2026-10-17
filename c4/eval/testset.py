"""Generation and loading of solver-labeled Connect Four test positions.

Positions are produced by epsilon-optimal self-play (at each ply, with
probability ``epsilon`` a uniformly random legal move is played, otherwise a
uniformly random pick among the solver's best moves) so that games are
realistic yet varied. For every game, exactly one non-terminal position is
sampled at a uniformly random ply and kept if its phase bucket (opening /
midgame / endgame) is not yet full and it is not a duplicate of an already
kept position (duplicates are detected via ``Board.key()``, including the
horizontally mirrored key).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from c4.board import WIDTH, Board
from c4.solver import Solver

PHASES = ("opening", "midgame", "endgame")


def classify_phase(num_moves: int) -> str:
    if num_moves <= 10:
        return "opening"
    if num_moves <= 25:
        return "midgame"
    return "endgame"


def _canonical_key(board: Board) -> int:
    return min(board.key(), board.mirror().key())


def _phase_targets(n: int) -> dict[str, int]:
    base, remainder = divmod(n, len(PHASES))
    targets = {}
    for i, phase in enumerate(PHASES):
        targets[phase] = base + (1 if i < remainder else 0)
    return targets


def _play_epsilon_optimal_game(solver: Solver, rng: random.Random, epsilon: float) -> list[Board]:
    """Play one game; return every non-terminal board visited (incl. the empty one)."""
    board = Board.empty()
    history = [board]
    while not board.is_terminal():
        legal = board.legal_moves()
        if rng.random() < epsilon:
            col = rng.choice(legal)
        else:
            col = rng.choice(solver.best_moves(board))
        board = board.play(col)
        if not board.is_terminal():
            history.append(board)
    return history


def _record_for(solver: Solver, board: Board, phase: str) -> dict:
    scores = solver.analyze(board)
    legal = board.legal_moves()
    best = solver.best_moves(board)
    return {
        "moves": "".join(str(col) for col in board.moves),
        "num_moves": board.num_moves,
        "phase": phase,
        "scores": [scores[col] for col in range(WIDTH)],
        "best_moves": best,
        "outcome": solver.outcome(board),
        "n_best": len(best),
        "n_legal": len(legal),
        "trivial": len(best) == len(legal),
    }


def generate_testset(
    n: int,
    seed: int = 0,
    epsilon: float = 0.5,
    solver: Optional[Solver] = None,
    show_progress: bool = True,
) -> list[dict]:
    """Generate ``n`` solver-labeled positions, balanced across game phases."""
    targets = _phase_targets(n)

    owns_solver = solver is None
    if owns_solver:
        solver = Solver()
        solver.start()

    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {phase: [] for phase in PHASES}
    seen: set[int] = set()

    pbar = tqdm(total=n, disable=not show_progress, desc="testset")
    try:
        while sum(len(b) for b in buckets.values()) < n:
            history = _play_epsilon_optimal_game(solver, rng, epsilon)
            board = rng.choice(history)
            phase = classify_phase(board.num_moves)
            if len(buckets[phase]) >= targets[phase]:
                continue

            ckey = _canonical_key(board)
            if ckey in seen:
                continue
            seen.add(ckey)

            buckets[phase].append(_record_for(solver, board, phase))
            pbar.update(1)
    finally:
        pbar.close()
        if owns_solver:
            solver.close()

    records: list[dict] = []
    for phase in PHASES:
        records.extend(buckets[phase])
    return records


def save_testset(records: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sample_balanced_subset(records: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A deterministic, phase-balanced sample of ``n`` records from
    ``records`` (e.g. a fixed, fast-to-evaluate subset of a big testset for
    frequent monitoring during training)."""
    rng = random.Random(seed)
    by_phase = {phase: [r for r in records if r["phase"] == phase] for phase in PHASES}
    targets = _phase_targets(n)
    subset: list[dict] = []
    for phase in PHASES:
        pool = by_phase[phase]
        k = min(targets[phase], len(pool))
        subset.extend(rng.sample(pool, k))
    rng.shuffle(subset)
    return subset


def load_testset(path: Path) -> list[dict]:
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
