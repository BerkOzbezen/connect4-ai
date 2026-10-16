"""Python wrapper around the compiled Pascal Pons Connect Four solver
(``third_party/bin/c4solver.exe``, built from the ``third_party/connect4``
submodule; see README.md for the build command).

The solver binary is a line-oriented stdin/stdout filter: each input line is
a 1-based move sequence (e.g. "343" = columns 3,4,3 in Pons' 1..7 indexing)
and, when started with ``-a``, each output line echoes the input followed by
7 space-separated scores (one per 0-based column, in order), using the
sentinel ``-1000`` for columns that cannot be played.

All scores are from the perspective of the player to move in the queried
position (negamax convention), matching the rest of this project:
  - a positive score means the player to move can force a win; the
    magnitude is ``(42 + 1 - num_moves_before_the_move) // 2``, i.e. bigger
    means a *faster* forced win.
  - a negative score means the player to move is forced to lose; the
    magnitude similarly reflects how soon.
  - 0 means a forced draw.

Column indices are 0-based everywhere in this file's public API; the
0-based <-> 1-based conversion required by the solver's stdin protocol is
done only here.

Important protocol detail: the solver's main loop prints *no* output line
at all for an invalid input line (including a move sequence that already
contains a winning move, i.e. a terminal position) -- it only writes to
stderr. Since this wrapper reads exactly one stdout line per request, ever
sending a terminal position's move sequence would desynchronise the pipe
(every later response would be shifted by one). Terminal positions and
immediate winning moves are therefore always resolved locally in Python,
never sent to the solver process.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from c4.board import HEIGHT, WIDTH, Board

NUM_CELLS = WIDTH * HEIGHT
_INVALID_MOVE = -1000

_SOLVER_DIR = Path(__file__).resolve().parent.parent / "third_party" / "bin"
_DEFAULT_EXE = _SOLVER_DIR / "c4solver.exe"
_DEFAULT_BOOK = "7x6.book"


class SolverError(RuntimeError):
    """Raised on solver process/protocol problems."""


class Solver:
    """Persistent handle to a single ``c4solver.exe -a`` subprocess.

    Usage::

        with Solver() as solver:
            scores = solver.analyze(board)
    """

    def __init__(
        self,
        exe_path: Optional[Path] = None,
        solver_dir: Optional[Path] = None,
        book: str = _DEFAULT_BOOK,
    ) -> None:
        self.exe_path = Path(exe_path) if exe_path is not None else _DEFAULT_EXE
        self.solver_dir = Path(solver_dir) if solver_dir is not None else self.exe_path.parent
        self.book = book
        self._proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "Solver":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def start(self) -> None:
        if self._proc is not None:
            return
        if not self.exe_path.exists():
            raise SolverError(
                f"solver executable not found: {self.exe_path}. "
                "See README.md for the build command."
            )
        self._proc = subprocess.Popen(
            [str(self.exe_path), "-a", "-b", self.book],
            cwd=str(self.solver_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def close(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()

    # -- low-level protocol --------------------------------------------

    def _raw_analyze(self, board: Board) -> list[int]:
        if self._proc is None:
            raise SolverError("solver not started; use `with Solver() as s:`")
        if board.is_terminal():
            raise SolverError("refusing to query the solver on a terminal position")

        line = "".join(str(col + 1) for col in board.moves)  # 0-based -> 1-based
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        out = self._proc.stdout.readline()
        if not out:
            raise SolverError("solver process exited unexpectedly")

        # The solver echoes the input line verbatim (with no separator) before
        # the scores, so strip it by its known length rather than splitting
        # on whitespace -- when `line` is empty (the starting position) there
        # is no echoed token at all, just a leading space before the scores.
        if not out.startswith(line):
            raise SolverError(f"unexpected solver output: {out!r}")
        parts = out[len(line) :].split()
        if len(parts) != WIDTH:
            raise SolverError(f"unexpected solver output: {out!r}")
        return [int(x) for x in parts]

    # -- public API ------------------------------------------------------

    def analyze(self, board: Board) -> dict[int, Optional[int]]:
        """Score of every column, from the perspective of the player to move.

        None for columns that cannot be played. Immediate winning moves and
        terminal boards are resolved locally without querying the solver
        process (see module docstring).
        """
        if board.is_terminal():
            return {col: None for col in range(WIDTH)}

        raw = self._raw_analyze(board)
        scores: dict[int, Optional[int]] = {}
        for col in range(WIDTH):
            if raw[col] == _INVALID_MOVE:
                scores[col] = None
            elif board.is_winning_move(col):
                scores[col] = (NUM_CELLS + 1 - board.num_moves) // 2
            else:
                scores[col] = raw[col]
        return scores

    def score(self, board: Board) -> int:
        """Score of the position, from the perspective of the player to move."""
        if board.is_terminal():
            return board.result()
        values = [v for v in self.analyze(board).values() if v is not None]
        return max(values)

    def best_moves(self, board: Board) -> list[int]:
        """All columns achieving the best score (there may be several)."""
        scores = self.analyze(board)
        valid = {col: s for col, s in scores.items() if s is not None}
        if not valid:
            return []
        best = max(valid.values())
        return [col for col, s in valid.items() if s == best]

    def outcome(self, board: Board) -> int:
        """+1 / 0 / -1: sign of score(board)."""
        s = self.score(board)
        if s > 0:
            return 1
        if s < 0:
            return -1
        return 0
