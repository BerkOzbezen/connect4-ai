"""M6 Bolum 3: td_linear_run1 diagnostic.

Why did the linear TD value function plateau / not improve much (its best
OMR-weak-nontrivial was at its *first* eval point -- see M4 session notes)?
For ~8 checkpoints (dense early, sparse later), report OMR on the "final"
split plus the self-play stats already logged in metrics.csv, print the
learned linear weights (first vs. last checkpoint) next to minimax's
hand-set weights for the same features, and plot the same OMR series for
td_cnn_run1 for comparison.

Estimated full run time: ~5-8 min (8 checkpoints x OMR on ~4000 positions,
cheap depth-1 agent).

Usage:
    python scripts/exp_td_linear_diag.py
    python scripts/exp_td_linear_diag.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from c4.agents.td_agent import TDAgent, default_device  # noqa: E402
from c4.agents.td_net import N_LINEAR_FEATURES, build_net  # noqa: E402
from c4.eval.checkpoints import checkpoint_games, list_checkpoints, pick_dense_then_sparse  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402

FEATURE_NAMES = (
    ["my_open2", "my_open3", "opp_open2", "opp_open3"]
    + [f"my_col{c}" for c in range(7)]
    + [f"opp_col{c}" for c in range(7)]
)
assert len(FEATURE_NAMES) == N_LINEAR_FEATURES

# Minimax's hand-set weights for the same features (c4/agents/minimax_agent.py):
# OPEN_TWO=2, OPEN_THREE=8, CENTER_COL_WEIGHT=[1,2,3,4,3,2,1] applied as
# +weight for my stones in that column, -weight for the opponent's.
_CENTER = [1, 2, 3, 4, 3, 2, 1]
MINIMAX_WEIGHTS = dict(
    zip(FEATURE_NAMES, [2, 8, -2, -8] + list(_CENTER) + [-w for w in _CENTER])
)


def _read_metrics(run_dir: Path) -> dict[int, dict]:
    with (run_dir / "metrics.csv").open(encoding="utf-8") as f:
        return {int(row["games_played"]): row for row in csv.DictReader(f)}


def omr_series(run_dir: Path, testset: list[dict], n_checkpoints: int, device, seed: int = 0) -> list[dict]:
    ckpts = pick_dense_then_sparse(list_checkpoints(run_dir), n_checkpoints)
    metrics = _read_metrics(run_dir)
    rows = []
    for ckpt_path in ckpts:
        games = checkpoint_games(ckpt_path)
        t0 = time.perf_counter()
        agent = TDAgent.from_checkpoint(ckpt_path, depth=1, device=device, seed=seed)
        res = evaluate_omr(agent, testset)
        m = metrics.get(games, {})
        rows.append(
            {
                "run": run_dir.name,
                "games_played": games,
                "omr_weak_nontrivial": res["omr_weak_nontrivial"],
                "omr_strong_nontrivial": res["omr_strong_nontrivial"],
                "selfplay_first_win_rate": m.get("selfplay_first_win_rate"),
                "avg_game_length": m.get("avg_game_length"),
                "avg_abs_v": m.get("avg_abs_v"),
            }
        )
        print(f"{run_dir.name} games={games}: omr_weak_nt={res['omr_weak_nontrivial']:.3f} [{time.perf_counter()-t0:.1f}s]")
    return rows


def print_linear_weights(run_dir: Path, device) -> None:
    ckpts = list_checkpoints(run_dir)
    first_ckpt, last_ckpt = ckpts[0], ckpts[-1]

    def weights_of(path: Path) -> list[float]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        net = build_net(ckpt["arch"])
        net.load_state_dict(ckpt["model_state"])
        return net.linear.weight.detach().cpu().view(-1).tolist()

    w_first = weights_of(first_ckpt)
    w_last = weights_of(last_ckpt)

    print(f"\n=== learned linear weights ({run_dir.name}) ===")
    print(f"{'feature':12s} {'minimax (hand)':>15s} {'first ckpt':>12s} {'last ckpt':>12s}")
    for name, mw, wf, wl in zip(FEATURE_NAMES, (MINIMAX_WEIGHTS[n] for n in FEATURE_NAMES), w_first, w_last):
        print(f"{name:12s} {mw:15.2f} {wf:12.3f} {wl:12.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M6: td_linear_run1 diagnostic")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--testset", type=str, default="data/testset_v1.jsonl")
    parser.add_argument("--split", type=str, default="final", choices=("all", "dev", "final"))
    parser.add_argument("--linear-run", type=str, default="runs/td_linear_run1")
    parser.add_argument("--cnn-run", type=str, default="runs/td_cnn_run1")
    parser.add_argument("--n-checkpoints", type=int, default=8)
    parser.add_argument("--out-csv", type=str, default="runs/m6/td_linear_diag.csv")
    parser.add_argument("--out-fig", type=str, default="reports/figures/td_linear_diag.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = default_device()

    if args.smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
        n_ckpt = 2
    else:
        testset = load_split(args.testset, split=args.split)
        n_ckpt = args.n_checkpoints
    print(f"testset: {len(testset)} positions")

    linear_run = Path(args.linear_run)
    cnn_run = Path(args.cnn_run)

    rows = omr_series(linear_run, testset, n_ckpt, device, seed=args.seed)
    rows += omr_series(cnn_run, testset, n_ckpt, device, seed=args.seed)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_csv}")

    print_linear_weights(linear_run, device)

    if not args.smoke:
        fig, ax = plt.subplots(figsize=(8, 5))
        for run_name, color in ((linear_run.name, "#1b9e77"), (cnn_run.name, "#d95f02")):
            pts = [r for r in rows if r["run"] == run_name]
            ax.plot(
                [r["games_played"] for r in pts],
                [r["omr_weak_nontrivial"] for r in pts],
                marker="o", color=color, label=run_name,
            )
        ax.set_xlabel("self-play games")
        ax.set_ylabel("OMR-weak (nontrivial)")
        ax.set_title("td_linear_run1 vs td_cnn_run1")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        out_fig = Path(args.out_fig)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=150, bbox_inches="tight")
        print(f"saved: {out_fig}")


if __name__ == "__main__":
    main()
