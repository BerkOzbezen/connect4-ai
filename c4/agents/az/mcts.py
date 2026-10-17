"""Batched PUCT MCTS over independent game trees.

Design: P independent trees (one per game being searched) are advanced in
lockstep for ``sims`` rounds. Each round, every tree's selection phase picks
exactly one leaf (no two simulations ever collide within the same tree in
the same round, so no virtual-loss bookkeeping is needed); all of that
round's non-terminal leaves across every tree are evaluated in a single
batched call to an ``evaluator`` function.

Perspective convention (matches the rest of the project): every Node's own
N/W/Q is from the perspective of the player to move *at that node*. Selecting
from a parent therefore flips the child's Q (``-child Q``) to the parent's
perspective, and backup flips sign at every step up the tree.

This module has no torch dependency: ``evaluator`` is any callable
``boards -> (policies, values)`` where ``policies[i]`` is a length-WIDTH
sequence of scores/probabilities (only the entries at legal columns are
ever read) and ``values[i]`` is a float. ``c4.agents.az.net.make_evaluator``
adapts a real ``AZNet`` to this interface; tests use plain Python
evaluators (uniform prior, a solver-backed value, ...) with no network at
all -- see tests/test_az.py.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

import numpy as np

from c4.board import WIDTH, Board

Evaluator = Callable[[Sequence[Board]], tuple[Sequence[Sequence[float]], Sequence[float]]]


class Node:
    __slots__ = ("board", "parent", "P", "N", "W", "children", "is_expanded", "terminal_value", "_pending_value")

    def __init__(self, board: Board, parent: Optional["Node"] = None, prior: float = 0.0):
        self.board = board
        self.parent = parent
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.children: dict[int, "Node"] = {}
        self.is_expanded = False
        # board.is_terminal() itself computes result() internally; calling
        # both would compute it twice per Node (this fires for every child
        # created during every MCTS expansion -- thousands of times per
        # self-play game, measurably expensive).
        self.terminal_value = board.result()
        self._pending_value = 0.0


def _select_child(node: Node, c_puct: float, q_init: float) -> tuple[int, Node]:
    sqrt_n = math.sqrt(node.N)
    best_score = -math.inf
    best_action = -1
    best_child = None
    for action, child in node.children.items():
        q = q_init if child.N == 0 else -(child.W / child.N)
        u = c_puct * child.P * sqrt_n / (1 + child.N)
        score = q + u
        if score > best_score:
            best_score = score
            best_action = action
            best_child = child
    assert best_child is not None
    return best_action, best_child


def _expand_batch(evaluator: Evaluator, nodes: list[Node]) -> None:
    """Evaluate every (non-terminal, unexpanded) node's board in one batch,
    create its children with the evaluator's priors, and stash the value on
    the node for the caller to use in backup."""
    if not nodes:
        return
    boards = [n.board for n in nodes]
    policies, values = evaluator(boards)
    for i, node in enumerate(nodes):
        policy = policies[i]
        for col in node.board.legal_moves():
            child_board = node.board.play(col)
            node.children[col] = Node(child_board, parent=node, prior=float(policy[col]))
        node.is_expanded = True
        node._pending_value = float(values[i])


def _add_dirichlet_noise(root: Node, alpha: float, eps: float, rng: random.Random) -> None:
    actions = list(root.children.keys())
    if not actions:
        return
    np_rng = np.random.default_rng(rng.randrange(2**31))
    noise = np_rng.dirichlet([alpha] * len(actions))
    for action, n in zip(actions, noise):
        child = root.children[action]
        child.P = (1 - eps) * child.P + eps * float(n)


def _backup(leaf: Node, value: float) -> None:
    node: Optional[Node] = leaf
    v = value
    while node is not None:
        node.N += 1
        node.W += v
        v = -v
        node = node.parent


def run_mcts(
    evaluator: Evaluator,
    boards: Sequence[Board],
    sims: int,
    c_puct: float,
    q_init: float = 0.0,
    add_dirichlet_noise: bool = False,
    dirichlet_alpha: float = 1.0,
    dirichlet_eps: float = 0.25,
    rng: Optional[random.Random] = None,
) -> list[Node]:
    """Run MCTS for a batch of independent root boards (none may be
    terminal). Returns the fully-searched root nodes."""
    roots = [Node(b) for b in boards]
    assert all(r.terminal_value is None for r in roots), "cannot run MCTS from a terminal board"

    _expand_batch(evaluator, roots)
    if add_dirichlet_noise:
        assert rng is not None
        for root in roots:
            _add_dirichlet_noise(root, dirichlet_alpha, dirichlet_eps, rng)

    for _ in range(sims):
        leaves: list[Node] = []
        for root in roots:
            node = root
            while node.is_expanded and node.terminal_value is None:
                _, node = _select_child(node, c_puct, q_init)
            leaves.append(node)

        to_expand = [leaf for leaf in leaves if leaf.terminal_value is None]
        _expand_batch(evaluator, to_expand)

        for leaf in leaves:
            value = leaf.terminal_value if leaf.terminal_value is not None else leaf._pending_value
            _backup(leaf, value)

    return roots


def root_pi(root: Node) -> list[float]:
    """Visit-count distribution over all 7 columns (0 for illegal ones)."""
    counts = [root.children[a].N if a in root.children else 0 for a in range(WIDTH)]
    total = sum(counts)
    if total == 0:
        return [0.0] * WIDTH
    return [c / total for c in counts]


def root_q(root: Node, q_init: float = 0.0) -> dict[int, float]:
    """Q(root, a) from the root's own perspective, for every legal a."""
    return {
        a: (q_init if child.N == 0 else -(child.W / child.N)) for a, child in root.children.items()
    }


def uniform_zero_evaluator(boards: Sequence[Board]) -> tuple[list[list[float]], list[float]]:
    """A network-free evaluator: uniform prior over legal moves, value 0.
    Useful for testing MCTS mechanics in isolation (search quality alone,
    no learned signal)."""
    policies = [[1.0 / WIDTH] * WIDTH for _ in boards]
    values = [0.0 for _ in boards]
    return policies, values


class CachingEvaluator:
    """Wraps an evaluator with a ``board.key()``-based cache, mirror-aware
    (a cache hit on the mirrored key is used with the policy reversed --
    value is mirror-invariant). Valid only within one self-play iteration,
    during which the network is held fixed; create a fresh instance (or
    call ``clear()``) every iteration. Root Dirichlet noise is applied by
    MCTS *after* this evaluator returns, so noise never pollutes the cache.
    """

    def __init__(self, base_evaluator: Evaluator):
        self.base = base_evaluator
        self.cache: dict[int, tuple[list[float], float]] = {}
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __call__(self, boards: Sequence[Board]) -> tuple[list[list[float]], list[float]]:
        results: list[Optional[tuple[list[float], float]]] = [None] * len(boards)
        miss_positions: list[int] = []
        miss_boards: list[Board] = []

        for i, board in enumerate(boards):
            key = board.key()
            entry = self.cache.get(key)
            if entry is not None:
                results[i] = entry
                self.hits += 1
                continue
            mirror_key = board.mirror().key()
            mirror_entry = self.cache.get(mirror_key)
            if mirror_entry is not None:
                mirror_policy, value = mirror_entry
                results[i] = (list(reversed(mirror_policy)), value)
                self.hits += 1
                continue
            miss_positions.append(i)
            miss_boards.append(board)
            self.misses += 1

        if miss_boards:
            policies, values = self.base(miss_boards)
            for j, i in enumerate(miss_positions):
                entry = (list(policies[j]), float(values[j]))
                results[i] = entry
                self.cache[boards[i].key()] = entry

        return [r[0] for r in results], [r[1] for r in results]
