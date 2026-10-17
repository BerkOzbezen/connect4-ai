"""Self-play TD(lambda) training for the value network (c4.agents.td_net).

No solver knowledge is ever used in here -- only self-play. The solver is
used only by the evaluation step (to read OMR off a solver-labeled test
set), purely for monitoring, never to shape the training targets.

Training data is generated in large synchronous batches of parallel games:
at every ply, every active game's legal children are evaluated through the
net in a single batched forward pass, which is what makes self-play fast
on a GPU.
"""

from __future__ import annotations

import csv
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from c4.agents.heuristic_agent import HeuristicAgent
from c4.agents.minimax_agent import MinimaxAgent
from c4.agents.td_agent import TDAgent, default_device
from c4.agents.td_net import build_net, evaluate_boards
from c4.board import Board
from c4.eval.metrics import evaluate_omr
from c4.eval.testset import load_testset, sample_balanced_subset
from c4.eval.tournament import play_match, tally_results

# -- self-play game generation -----------------------------------------------


@dataclass
class Step:
    board: Board
    col: int
    is_greedy: bool
    v_child: float
    child_terminal_result: Optional[int]  # board.result() of the resulting child, if terminal


def _argmax_cols(qs: dict[int, float]) -> list[int]:
    best = max(qs.values())
    return [c for c, v in qs.items() if v == best]


def choose_move(
    qs: dict[int, float], exploration: dict, progress: float, rng: random.Random
) -> tuple[int, bool]:
    """Pick a column given q-values; returns (col, is_greedy)."""
    best_cols = _argmax_cols(qs)
    etype = exploration.get("type", "epsilon_greedy")
    if etype == "epsilon_greedy":
        eps_start = exploration.get("epsilon_start", 0.2)
        eps_end = exploration.get("epsilon_end", 0.05)
        t = min(max(progress, 0.0), 1.0)
        epsilon = eps_start + (eps_end - eps_start) * t
        if rng.random() < epsilon:
            col = rng.choice(list(qs.keys()))
        else:
            col = rng.choice(best_cols)
    elif etype == "softmax":
        tau = exploration.get("tau", 1.0)
        cols = list(qs.keys())
        weights = [math.exp(qs[c] / tau) for c in cols]
        col = rng.choices(cols, weights=weights, k=1)[0]
    else:
        raise ValueError(f"unknown exploration type: {etype!r}")
    return col, col in best_cols


def play_batch(
    net: nn.Module,
    device: torch.device,
    n_games: int,
    opening_max_moves: int,
    exploration: dict,
    progress: float,
    rng: random.Random,
) -> tuple[list[list[Step]], list[Board]]:
    """Play ``n_games`` games to completion with batched V(child) calls.

    Returns (trajectories, final_boards). Each trajectory is the list of
    recorded Steps *after* the random opening (the opening's own moves are
    not recorded as training data). A trajectory can be empty if the random
    opening itself already ended the game.
    """
    boards: list[Board] = []
    for _ in range(n_games):
        b = Board.empty()
        n_opening = rng.randint(0, opening_max_moves)
        for _ in range(n_opening):
            if b.is_terminal():
                break
            b = b.play(rng.choice(b.legal_moves()))
        boards.append(b)

    trajectories: list[list[Step]] = [[] for _ in range(n_games)]
    active = [i for i in range(n_games) if not boards[i].is_terminal()]

    while active:
        all_children: list[Board] = []
        owners: list[tuple[int, int]] = []
        for i in active:
            b = boards[i]
            for col in b.legal_moves():
                all_children.append(b.play(col))
                owners.append((i, col))

        values = evaluate_boards(net, all_children, device).detach().cpu().tolist()

        per_game_q: dict[int, dict[int, float]] = {i: {} for i in active}
        per_game_vchild: dict[int, dict[int, float]] = {i: {} for i in active}
        per_game_child: dict[int, dict[int, Board]] = {i: {} for i in active}
        for (i, col), child, v in zip(owners, all_children, values):
            if boards[i].is_winning_move(col):
                q = 1.0
            elif child.is_terminal():  # not a winning move -> must be a draw
                q = 0.0
            else:
                q = -v
            per_game_q[i][col] = q
            per_game_vchild[i][col] = v
            per_game_child[i][col] = child

        new_active = []
        for i in active:
            col, is_greedy = choose_move(per_game_q[i], exploration, progress, rng)
            child = per_game_child[i][col]
            trajectories[i].append(
                Step(
                    board=boards[i],
                    col=col,
                    is_greedy=is_greedy,
                    v_child=per_game_vchild[i][col],
                    child_terminal_result=child.result() if child.is_terminal() else None,
                )
            )
            boards[i] = child
            if not child.is_terminal():
                new_active.append(i)
        active = new_active

    return trajectories, boards


def compute_targets(trajectory: list[Step], lam: float) -> list[float]:
    """TD(lambda) returns G_t for every step, from the perspective of the
    player to move at that step (see CLAUDE.md / Bolum C for the exact
    recursion this implements)."""
    n = len(trajectory)
    targets = [0.0] * n
    last = trajectory[-1]
    assert last.child_terminal_result is not None
    targets[-1] = 1.0 if last.child_terminal_result == -1 else 0.0
    for t in range(n - 2, -1, -1):
        v_child = trajectory[t].v_child
        if trajectory[t + 1].is_greedy:
            targets[t] = -((1 - lam) * v_child + lam * targets[t + 1])
        else:
            targets[t] = -v_child
    return targets


# -- replay buffer -----------------------------------------------------------


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.boards: deque = deque(maxlen=capacity)
        self.targets: deque = deque(maxlen=capacity)

    def push_with_mirror(self, board: Board, target: float) -> None:
        self.boards.append(board)
        self.targets.append(target)
        self.boards.append(board.mirror())
        self.targets.append(target)

    def __len__(self) -> int:
        return len(self.boards)

    def sample(self, batch_size: int, rng: random.Random) -> tuple[list[Board], list[float]]:
        n = len(self.boards)
        idx = [rng.randrange(n) for _ in range(batch_size)]
        return [self.boards[i] for i in idx], [self.targets[i] for i in idx]


# -- self-play / training stats ----------------------------------------------


def _winner_seat(final_board: Board) -> Optional[int]:
    if final_board.result() == 0:
        return None
    return 2 if final_board.current_player == 1 else 1


# -- checkpoint I/O -----------------------------------------------------------


def save_checkpoint(
    path: Path,
    net: nn.Module,
    optimizer,
    arch: str,
    games_played: int,
    config: dict,
    elapsed_total_s: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "model_state": net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "games_played": games_played,
            "config": config,
            "elapsed_total_s": elapsed_total_s,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = build_net(ckpt["arch"]).to(device)
    net.load_state_dict(ckpt["model_state"])
    return net, ckpt


# -- main training loop -------------------------------------------------------


METRICS_FIELDS = [
    "games_played",
    "omr_weak",
    "omr_weak_nontrivial",
    "omr_strong",
    "omr_strong_nontrivial",
    "win_rate_heuristic",
    "draw_rate_heuristic",
    "loss_rate_heuristic",
    "win_rate_minimax2",
    "draw_rate_minimax2",
    "loss_rate_minimax2",
    "selfplay_first_win_rate",
    "selfplay_draw_rate",
    "avg_game_length",
    "avg_abs_v",
    "loss",
    "games_per_sec",
    "elapsed_s",
    "elapsed_total_s",
]


def train(config: dict, run_dir: Path, resume_path: Optional[Path] = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    device = default_device()
    seed = config.get("seed", 0)
    rng = random.Random(seed)

    arch = config["arch"]
    games_played = 0
    elapsed_total_s = 0.0
    if resume_path is not None:
        net, ckpt = load_checkpoint(resume_path, device)
        games_played = ckpt["games_played"]
        elapsed_total_s = ckpt.get("elapsed_total_s", 0.0)
        print(f"resumed from {resume_path} at games_played={games_played}")
    else:
        net = build_net(arch).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.get("lr", 1e-3))
    if resume_path is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    buffer = ReplayBuffer(config.get("buffer_size", 200_000))
    lam = config.get("lambda", 0.7)
    exploration = config.get("exploration", {"type": "epsilon_greedy", "epsilon_start": 0.2, "epsilon_end": 0.05})
    parallel_games = config.get("parallel_games", 256)
    batch_size = config.get("batch_size", 256)
    updates_per_iter = config.get("updates_per_iter", 32)
    total_games = config["total_games"]
    eval_every = config.get("eval_every", 5000)
    opening_max_moves = config.get("opening_max_moves", 4)

    testset_path = Path(config.get("testset_path", "data/testset_v1.jsonl"))
    eval_subset_size = config.get("eval_subset_size", 1000)
    testset = load_testset(testset_path)
    eval_subset = sample_balanced_subset(testset, eval_subset_size, seed=seed)

    heuristic_agent = HeuristicAgent(seed=seed, name="heuristic")
    minimax2_agent = MinimaxAgent(depth=2, seed=seed, name="minimax2")

    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists() or resume_path is None:
        with metrics_path.open("w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=METRICS_FIELDS).writeheader()

    # running stats, reset after every eval report
    stat_games = 0
    stat_first_wins = 0
    stat_draws = 0
    stat_total_length = 0
    stat_abs_v_sum = 0.0
    stat_abs_v_count = 0
    stat_losses: list[float] = []
    stat_gen_time = 0.0

    next_eval_boundary = ((games_played // eval_every) + 1) * eval_every

    while games_played < total_games:
        iter_t0 = time.perf_counter()
        t0 = iter_t0
        progress = games_played / total_games
        trajectories, final_boards = play_batch(
            net, device, parallel_games, opening_max_moves, exploration, progress, rng
        )
        gen_time = time.perf_counter() - t0
        stat_gen_time += gen_time

        for traj, final_board in zip(trajectories, final_boards):
            stat_games += 1
            stat_total_length += final_board.num_moves
            seat = _winner_seat(final_board)
            if seat is None:
                stat_draws += 1
            elif seat == 1:
                stat_first_wins += 1
            for step in traj:
                stat_abs_v_sum += abs(step.v_child)
                stat_abs_v_count += 1
            if not traj:
                continue
            targets = compute_targets(traj, lam)
            for step, g in zip(traj, targets):
                buffer.push_with_mirror(step.board, g)

        games_played += len(trajectories)

        for _ in range(updates_per_iter):
            if len(buffer) < batch_size:
                break
            boards_b, targets_b = buffer.sample(batch_size, rng)
            x = net.to_batch(boards_b, device)
            y = torch.tensor(targets_b, dtype=torch.float32, device=device)
            net.train()
            pred = net(x)
            loss = torch.nn.functional.mse_loss(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            stat_losses.append(loss.item())

        elapsed_total_s += time.perf_counter() - iter_t0

        if games_played >= next_eval_boundary or games_played >= total_games:
            elapsed = stat_gen_time
            games_per_sec = stat_games / elapsed if elapsed > 0 else 0.0

            td_agent = TDAgent(net, device=device, depth=1, seed=seed)
            omr = evaluate_omr(td_agent, eval_subset)
            res_h = play_match(td_agent, heuristic_agent, n_games=20, seed=seed)
            res_m2 = play_match(td_agent, minimax2_agent, n_games=20, seed=seed + 1)
            w_h, d_h, l_h = tally_results(res_h, td_agent.name)
            w_m2, d_m2, l_m2 = tally_results(res_m2, td_agent.name)

            row = {
                "games_played": games_played,
                "omr_weak": omr["omr_weak"],
                "omr_weak_nontrivial": omr["omr_weak_nontrivial"],
                "omr_strong": omr["omr_strong"],
                "omr_strong_nontrivial": omr["omr_strong_nontrivial"],
                "win_rate_heuristic": w_h / 20,
                "draw_rate_heuristic": d_h / 20,
                "loss_rate_heuristic": l_h / 20,
                "win_rate_minimax2": w_m2 / 20,
                "draw_rate_minimax2": d_m2 / 20,
                "loss_rate_minimax2": l_m2 / 20,
                "selfplay_first_win_rate": stat_first_wins / stat_games if stat_games else None,
                "selfplay_draw_rate": stat_draws / stat_games if stat_games else None,
                "avg_game_length": stat_total_length / stat_games if stat_games else None,
                "avg_abs_v": stat_abs_v_sum / stat_abs_v_count if stat_abs_v_count else None,
                "loss": sum(stat_losses) / len(stat_losses) if stat_losses else None,
                "games_per_sec": games_per_sec,
                "elapsed_s": elapsed,
                "elapsed_total_s": elapsed_total_s,
            }
            with metrics_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=METRICS_FIELDS).writerow(row)

            ckpt_path = run_dir / f"ckpt_{games_played}.pt"
            save_checkpoint(ckpt_path, net, optimizer, arch, games_played, config, elapsed_total_s)

            print(
                f"games={games_played:>7d} omr_weak={row['omr_weak']:.3f} "
                f"omr_strong={row['omr_strong']:.3f} vs_heur={w_h}/{d_h}/{l_h} "
                f"vs_mm2={w_m2}/{d_m2}/{l_m2} loss={row['loss']:.4f} "
                f"games/s={games_per_sec:.1f} ckpt={ckpt_path.name}"
            )

            stat_games = 0
            stat_first_wins = 0
            stat_draws = 0
            stat_total_length = 0
            stat_abs_v_sum = 0.0
            stat_abs_v_count = 0
            stat_losses = []
            stat_gen_time = 0.0
            next_eval_boundary += eval_every
