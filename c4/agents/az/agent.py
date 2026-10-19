"""Agent that plays using MCTS guided by a trained policy/value network."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import torch

from c4.agents.base import Agent
from c4.agents.az.mcts import run_mcts, root_q
from c4.agents.az.net import AZNet, evaluate_boards, make_evaluator
from c4.board import WIDTH, Board


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AZAgent(Agent):
    """sims=0: raw policy argmax, no search. sims>0: noiseless MCTS, the
    most-visited root action (ties broken by the seeded RNG)."""

    name = "az"

    def __init__(
        self,
        net: AZNet,
        device: Optional[torch.device] = None,
        sims: int = 100,
        c_puct: float = 2.0,
        q_init: float = 0.0,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        self.device = device or default_device()
        self.net = net.to(self.device)
        self.net.eval()
        self.sims = sims
        self.c_puct = c_puct
        self.q_init = q_init
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name
        self._evaluator = make_evaluator(self.net, self.device)

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        sims: int = 100,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> "AZAgent":
        device = device or default_device()
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        net = AZNet(channels=cfg.get("channels", 64), res_blocks=cfg.get("res_blocks", 5))
        net.load_state_dict(ckpt["model_state"])
        return cls(
            net,
            device=device,
            sims=sims,
            c_puct=cfg.get("c_puct", 2.0),
            seed=seed,
            name=name,
        )

    def _raw_policy_best(self, board: Board) -> tuple[list[float], int]:
        policy, _ = evaluate_boards(self.net, [board], self.device)
        probs = policy[0].cpu().tolist()
        legal = board.legal_moves()
        best = max(probs[c] for c in legal)
        best_cols = [c for c in legal if probs[c] == best]
        return probs, self.rng.choice(best_cols)

    def select_move(self, board: Board) -> int:
        if self.sims == 0:
            _, col = self._raw_policy_best(board)
            return col
        roots = run_mcts(self._evaluator, [board], sims=self.sims, c_puct=self.c_puct, q_init=self.q_init)
        root = roots[0]
        best = max(child.N for child in root.children.values())
        best_cols = [a for a, child in root.children.items() if child.N == best]
        return self.rng.choice(best_cols)

    def move_scores(self, board: Board) -> dict[int, float]:
        """Root Q values (sims>0), or raw masked policy probabilities as a
        stand-in when sims=0 (there is no tree, hence no Q, in that mode)."""
        if self.sims == 0:
            probs, _ = self._raw_policy_best(board)
            return {c: probs[c] for c in board.legal_moves()}
        roots = run_mcts(self._evaluator, [board], sims=self.sims, c_puct=self.c_puct, q_init=self.q_init)
        return root_q(roots[0], self.q_init)

    def analyze(self, board: Board) -> dict:
        """Root visit distribution, per-column Q, and the network's raw root
        value estimate -- everything the M8 demo's "thinking" display needs.
        Backward-compatible addition: does not change select_move/move_scores.

        ``visits``: length-WIDTH visit counts (None if sims=0, no tree is
        built). ``q``: length-WIDTH, None for illegal columns (root Q when
        sims>0, else the raw masked policy probability). ``value``: the raw
        network value V(board), independent of search depth.
        """
        legal = set(board.legal_moves())
        policy, value = evaluate_boards(self.net, [board], self.device)
        net_value = float(value[0])

        if self.sims == 0:
            probs = policy[0].cpu().tolist()
            q = [probs[c] if c in legal else None for c in range(WIDTH)]
            return {"visits": None, "q": q, "value": net_value}

        roots = run_mcts(self._evaluator, [board], sims=self.sims, c_puct=self.c_puct, q_init=self.q_init)
        root = roots[0]
        visits = [root.children[c].N if c in root.children else 0 for c in range(WIDTH)]
        qvals = root_q(root, self.q_init)
        q = [qvals.get(c) if c in legal else None for c in range(WIDTH)]
        return {"visits": visits, "q": q, "value": net_value}
