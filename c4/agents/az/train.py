"""Self-play training loop for the AlphaZero-lite net (c4.agents.az.net).

No solver knowledge is ever used in here -- only self-play. The solver is
used only by the (optional) evaluation step, which reads OMR off a
solver-labeled test set purely for monitoring.
"""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from c4.agents.az.agent import AZAgent, default_device
from c4.agents.az.net import AZNet, boards_to_tensor, evaluate_boards, legal_mask_tensor
from c4.agents.az.selfplay import ReplayBuffer, compute_z, play_batch_games
from c4.agents.minimax_agent import MinimaxAgent
from c4.board import Board
from c4.eval.metrics import evaluate_omr
from c4.eval.testset import load_testset, sample_balanced_subset
from c4.eval.tournament import play_match, tally_results


def value_outcome_correlation(net: AZNet, device: torch.device, records: list[dict]) -> Optional[float]:
    """Pearson correlation between the net's raw value output V(board) and
    the solver-labeled outcome (+1/0/-1, same perspective) for a list of
    testset records. None if there's no variance to correlate (degenerate
    case, e.g. empty records or a constant-output net)."""
    if not records:
        return None
    boards = [Board.from_moves(r["moves"]) for r in records]
    outcomes = np.array([float(r["outcome"]) for r in records])
    net.eval()
    _, values = evaluate_boards(net, boards, device)
    v = np.asarray(values.cpu().tolist())
    if v.std() == 0 or outcomes.std() == 0:
        return None
    return float(np.corrcoef(v, outcomes)[0, 1])


def policy_value_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    target_pi: torch.Tensor,
    target_z: torch.Tensor,
    legal_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(policy_loss, value_loss). Masking uses a large finite negative
    number (not -inf) so illegal columns contribute exactly 0 without ever
    producing a 0 * -inf = NaN in the backward pass."""
    masked_logits = policy_logits.masked_fill(~legal_mask, -1e9)
    log_probs = torch.log_softmax(masked_logits, dim=1)
    policy_loss = -(target_pi * log_probs).sum(dim=1).mean()
    value_loss = torch.nn.functional.mse_loss(value_pred, target_z)
    return policy_loss, value_loss


def save_checkpoint(path: Path, net: AZNet, optimizer, games_played: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "games_played": games_played,
            "config": config,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device, config: dict):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = AZNet(channels=config.get("channels", 64), res_blocks=config.get("res_blocks", 5)).to(device)
    net.load_state_dict(ckpt["model_state"])
    return net, ckpt


METRICS_FIELDS = [
    "games_played",
    "omr_weak_sims0",
    "omr_weak_nontrivial_sims0",
    "omr_strong_sims0",
    "omr_strong_nontrivial_sims0",
    "omr_weak_mcts",
    "omr_weak_nontrivial_mcts",
    "omr_strong_mcts",
    "omr_strong_nontrivial_mcts",
    "value_outcome_corr",
    "win_rate_minimax2",
    "draw_rate_minimax2",
    "loss_rate_minimax2",
    "win_rate_minimax6",
    "draw_rate_minimax6",
    "loss_rate_minimax6",
    "selfplay_first_win_rate",
    "avg_game_length",
    "policy_loss",
    "value_loss",
    "loss",
    "games_per_sec",
    "cache_hit_rate",
    "elapsed_s",
    "elapsed_total_s",
]


def train(config: dict, run_dir: Path, resume_path: Optional[Path] = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    device = default_device()
    seed = config.get("seed", 0)
    rng = random.Random(seed)

    games_played = 0
    elapsed_total_s = 0.0
    if resume_path is not None:
        net, ckpt = load_checkpoint(resume_path, device, config)
        games_played = ckpt["games_played"]
        print(f"resumed from {resume_path} at games_played={games_played}")
    else:
        net = AZNet(channels=config.get("channels", 64), res_blocks=config.get("res_blocks", 5)).to(device)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=config.get("lr", 1e-3), weight_decay=config.get("weight_decay", 1e-4)
    )
    if resume_path is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    sims = config.get("sims", 100)
    c_puct = config.get("c_puct", 2.0)
    q_init = config.get("q_init", 0.0)
    dirichlet_alpha = config.get("dirichlet_alpha", 1.0)
    dirichlet_eps = config.get("dirichlet_eps", 0.25)
    temp_moves = config.get("temp_moves", 8)
    parallel_games = config.get("parallel_games", 32)
    games_per_iter = config.get("games_per_iter", parallel_games)
    train_steps_per_iter = config.get("train_steps_per_iter", 32)
    batch_size = config.get("batch_size", 256)
    total_games = config["total_games"]
    eval_every = config.get("eval_every", 1000)
    eval_sims = config.get("eval_sims", 50)
    use_amp = config.get("use_amp", False)
    fast_io = config.get("fast_io", False)
    use_cache = config.get("use_cache", False)
    buffer = ReplayBuffer(config.get("buffer_positions", 150_000))

    testset_path = Path(config.get("testset_path", "data/testset_v1.jsonl"))
    eval_subset_size = config.get("eval_subset_size", 1000)
    testset = load_testset(testset_path)
    eval_subset = sample_balanced_subset(testset, eval_subset_size, seed=seed)

    minimax2_agent = MinimaxAgent(depth=2, seed=seed, name="minimax2")
    minimax6_agent = MinimaxAgent(depth=6, seed=seed, name="minimax6")

    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists() or resume_path is None:
        with metrics_path.open("w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=METRICS_FIELDS).writeheader()

    stat_games = 0
    stat_first_wins = 0
    stat_total_length = 0
    stat_policy_losses: list[float] = []
    stat_value_losses: list[float] = []
    stat_gen_time = 0.0
    stat_hit_rates: list[float] = []

    next_eval_boundary = ((games_played // eval_every) + 1) * eval_every

    while games_played < total_games:
        iter_t0 = time.perf_counter()

        remaining_in_iter = games_per_iter
        while remaining_in_iter > 0:
            batch_n = min(parallel_games, remaining_in_iter)
            t0 = time.perf_counter()
            trajectories, final_boards, hit_rate = play_batch_games(
                net,
                device,
                batch_n,
                sims,
                c_puct,
                temp_moves,
                dirichlet_alpha,
                dirichlet_eps,
                q_init,
                rng,
                use_amp=use_amp,
                fast_io=fast_io,
                use_cache=use_cache,
            )
            stat_gen_time += time.perf_counter() - t0
            if hit_rate is not None:
                stat_hit_rates.append(hit_rate)

            for traj, final_board in zip(trajectories, final_boards):
                stat_games += 1
                stat_total_length += final_board.num_moves
                seat = 2 if final_board.current_player == 1 else 1
                if final_board.result() != 0 and seat == 1:
                    stat_first_wins += 1
                zs = compute_z(traj, final_board)
                for pos, z in zip(traj, zs):
                    buffer.push_with_mirror(pos.board, pos.pi, z)

            games_played += batch_n
            remaining_in_iter -= batch_n

        for _ in range(train_steps_per_iter):
            if len(buffer) < batch_size:
                break
            boards_b, pis_b, zs_b = buffer.sample(batch_size, rng)
            x = boards_to_tensor(boards_b, device)
            mask = legal_mask_tensor(boards_b, device)
            target_pi = torch.tensor(pis_b, dtype=torch.float32, device=device)
            target_z = torch.tensor(zs_b, dtype=torch.float32, device=device)
            net.train()
            logits, value = net(x)
            policy_loss, value_loss = policy_value_loss(logits, value, target_pi, target_z, mask)
            loss = policy_loss + value_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            stat_policy_losses.append(policy_loss.item())
            stat_value_losses.append(value_loss.item())

        elapsed_total_s += time.perf_counter() - iter_t0

        if games_played >= next_eval_boundary or games_played >= total_games:
            elapsed = stat_gen_time
            games_per_sec = stat_games / elapsed if elapsed > 0 else 0.0

            agent_sims0 = AZAgent(net, device=device, sims=0, seed=seed)
            omr0 = evaluate_omr(agent_sims0, eval_subset)
            agent_mcts = AZAgent(net, device=device, sims=eval_sims, c_puct=c_puct, q_init=q_init, seed=seed)
            omr_m = evaluate_omr(agent_mcts, eval_subset)
            value_corr = value_outcome_correlation(net, device, eval_subset)

            res_m2 = play_match(agent_mcts, minimax2_agent, n_games=20, seed=seed)
            res_m6 = play_match(agent_mcts, minimax6_agent, n_games=20, seed=seed + 1)
            w_m2, d_m2, l_m2 = tally_results(res_m2, agent_mcts.name)
            w_m6, d_m6, l_m6 = tally_results(res_m6, agent_mcts.name)

            policy_loss_avg = sum(stat_policy_losses) / len(stat_policy_losses) if stat_policy_losses else None
            value_loss_avg = sum(stat_value_losses) / len(stat_value_losses) if stat_value_losses else None
            loss_avg = (
                policy_loss_avg + value_loss_avg if policy_loss_avg is not None and value_loss_avg is not None else None
            )

            row = {
                "games_played": games_played,
                "omr_weak_sims0": omr0["omr_weak"],
                "omr_weak_nontrivial_sims0": omr0["omr_weak_nontrivial"],
                "omr_strong_sims0": omr0["omr_strong"],
                "omr_strong_nontrivial_sims0": omr0["omr_strong_nontrivial"],
                "omr_weak_mcts": omr_m["omr_weak"],
                "omr_weak_nontrivial_mcts": omr_m["omr_weak_nontrivial"],
                "omr_strong_mcts": omr_m["omr_strong"],
                "omr_strong_nontrivial_mcts": omr_m["omr_strong_nontrivial"],
                "value_outcome_corr": value_corr,
                "win_rate_minimax2": w_m2 / 20,
                "draw_rate_minimax2": d_m2 / 20,
                "loss_rate_minimax2": l_m2 / 20,
                "win_rate_minimax6": w_m6 / 20,
                "draw_rate_minimax6": d_m6 / 20,
                "loss_rate_minimax6": l_m6 / 20,
                "selfplay_first_win_rate": stat_first_wins / stat_games if stat_games else None,
                "avg_game_length": stat_total_length / stat_games if stat_games else None,
                "policy_loss": policy_loss_avg,
                "value_loss": value_loss_avg,
                "loss": loss_avg,
                "games_per_sec": games_per_sec,
                "cache_hit_rate": sum(stat_hit_rates) / len(stat_hit_rates) if stat_hit_rates else None,
                "elapsed_s": elapsed,
                "elapsed_total_s": elapsed_total_s,
            }
            with metrics_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=METRICS_FIELDS).writerow(row)

            ckpt_path = run_dir / f"ckpt_{games_played}.pt"
            save_checkpoint(ckpt_path, net, optimizer, games_played, config)

            corr_str = f"{value_corr:.3f}" if value_corr is not None else "n/a"
            print(
                f"games={games_played:>7d} omr_weak(mcts)={row['omr_weak_mcts']:.3f} "
                f"omr_weak(sims0)={row['omr_weak_sims0']:.3f} value_corr={corr_str} "
                f"vs_mm2={w_m2}/{d_m2}/{l_m2} "
                f"vs_mm6={w_m6}/{d_m6}/{l_m6} loss={loss_avg:.4f} "
                f"games/s={games_per_sec:.1f} ckpt={ckpt_path.name}"
            )

            stat_games = 0
            stat_first_wins = 0
            stat_total_length = 0
            stat_policy_losses = []
            stat_value_losses = []
            stat_gen_time = 0.0
            stat_hit_rates = []
            next_eval_boundary += eval_every
