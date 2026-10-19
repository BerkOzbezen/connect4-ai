"""M7 Bolum 4: the 8 report figures (reports/figures/, 300 dpi).

Each fig_N function is independently callable/testable; main() builds all
8 (or just --only N). Uses scripts/plotting_common.py for a palette that's
consistent across every figure (same agent/family -> same color
everywhere), and reads only already-produced M6/M7 outputs plus a
handful of cheap offline recomputations (az_run1_long's value/outcome
correlation series, which that run's metrics.csv never logged -- see
fig_2) -- no retraining, no new self-play/search runs beyond fast forward
passes.

Usage:
    python scripts/make_figures.py
    python scripts/make_figures.py --only 2
    python scripts/make_figures.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from c4.agents.az.net import AZNet  # noqa: E402
from c4.agents.az.train import value_outcome_correlation  # noqa: E402
from c4.agents.td_agent import default_device  # noqa: E402
from c4.agents.td_net import build_net  # noqa: E402
from c4.eval.checkpoints import checkpoint_games, list_checkpoints, pick_dense_then_sparse  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from scripts.exp_td_linear_diag import FEATURE_NAMES, MINIMAX_WEIGHTS  # noqa: E402
from scripts.plotting_common import (  # noqa: E402
    AQUA,
    BLUE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    MAGENTA,
    ORANGE,
    STATUS_CRITICAL,
    STATUS_GOOD,
    STATUS_WARNING,
    YELLOW,
    color_for,
    new_figure,
    save,
)

FIGURES_DIR = Path("reports/figures")


def _read_metrics_rows(run_dir: Path) -> list[dict]:
    with (Path(run_dir) / "metrics.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _cumsum(rows: list[dict], field: str) -> list[float]:
    total = 0.0
    out = []
    for row in rows:
        total += float(row[field])
        out.append(total)
    return out


def _minutes_axis(rows: list[dict]) -> list[float]:
    """Cumulative wall-clock minutes. az_run2_long's metrics.csv already
    logs a cumulative elapsed_total_s (use directly); older runs
    (td_cnn_run1, td_linear_run1, az_run1_long) only log elapsed_s per
    row, so cumsum it ourselves."""
    if "elapsed_total_s" in rows[0]:
        return [float(r["elapsed_total_s"]) / 60.0 for r in rows]
    return [t / 60.0 for t in _cumsum(rows, "elapsed_s")]


def fig_1_learning_curves(out_path: Path = FIGURES_DIR / "learning_curves.png") -> None:
    """OMR-weak (nontrivial) vs self-play games, in two panels (games,
    wall-clock minutes), for td_cnn_run1, td_linear_run1, az_run2_long.
    All three are evaluated on the 1000-position *dev* monitoring subset
    during training (not the final split) -- every training config used
    eval_subset_size=1000, seed=0, matching c4/eval/splits.py's dev
    definition exactly."""
    td_cnn = _read_metrics_rows("runs/td_cnn_run1")
    td_linear = _read_metrics_rows("runs/td_linear_run1")
    az = _read_metrics_rows("runs/az_run2_long")

    series = [
        ("td_cnn", td_cnn, "omr_weak_nontrivial", "-", BLUE),
        ("td_linear", td_linear, "omr_weak_nontrivial", "-", AQUA),
        ("az (MCTS, sims=50)", az, "omr_weak_nontrivial_mcts", "-", ORANGE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    for name, rows, field, ls, color in series:
        games = [float(r["games_played"]) for r in rows]
        y = [float(r[field]) for r in rows]
        ax1.plot(games, y, linestyle=ls, color=color, marker="o", markersize=3, label=name)
        ax2.plot(_minutes_axis(rows), y, linestyle=ls, color=color, marker="o", markersize=3, label=name)

    ax1.set_xlabel("self-play oyun sayisi")
    ax2.set_xlabel("duvar saati (dakika)")
    for ax in (ax1, ax2):
        ax.set_ylabel("OMR-weak (nontrivial, dev kume)")
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_title("Oyun sayisina gore")
    ax2.set_title("Duvar saatine gore")
    ax1.legend(fontsize=8, loc="lower right")
    fig.suptitle("Ogrenme egrileri (td_cnn, td_linear, az_run2_long) -- dev kume (n=1000)", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def _value_outcome_corr_series(run_dir: str, testset: list[dict], device, n_checkpoints: int) -> list[tuple[int, float]]:
    ckpts = pick_dense_then_sparse(list_checkpoints(run_dir), n_checkpoints)
    out = []
    for ckpt_path in ckpts:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        net = AZNet(channels=cfg.get("channels", 64), res_blocks=cfg.get("res_blocks", 5)).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        corr = value_outcome_correlation(net, device, testset)
        out.append((checkpoint_games(ckpt_path), corr if corr is not None else float("nan")))
    return out


def fig_2_buggy_vs_fixed_case_study(
    out_path: Path = FIGURES_DIR / "case_study_az_bug.png", n_checkpoints: int = 31, smoke: bool = False
) -> None:
    """az_run1_long (compute_z sign bug) vs az_run2_long (fixed): OMR and
    value/outcome correlation over training. az_run2_long logs
    value_outcome_corr directly; az_run1_long's metrics.csv predates that
    column, so it's recomputed offline here (cheap: one forward pass per
    checkpoint over the final split, no search)."""
    device = default_device()
    testset = load_split("data/testset_smoke.jsonl", split="all")[:30] if smoke else load_split("data/testset_v1.jsonl", split="final")
    n_ckpt = 3 if smoke else n_checkpoints

    run1_rows = _read_metrics_rows("runs/az_run1_long")
    run2_rows = _read_metrics_rows("runs/az_run2_long")
    run1_corr = _value_outcome_corr_series("runs/az_run1_long", testset, device, n_ckpt)
    run2_games = [int(r["games_played"]) for r in run2_rows]
    run2_corr_by_games = {int(r["games_played"]): float(r["value_outcome_corr"]) for r in run2_rows if r.get("value_outcome_corr")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    ax1.plot([int(r["games_played"]) for r in run1_rows], [float(r["omr_weak_nontrivial_mcts"]) for r in run1_rows],
              color=MAGENTA, marker="o", markersize=3, label="az_run1_long (hatali, isaret hatasi)")
    ax1.plot(run2_games, [float(r["omr_weak_nontrivial_mcts"]) for r in run2_rows],
              color=ORANGE, marker="o", markersize=3, label="az_run2_long (duzeltilmis)")
    ax1.set_ylabel("OMR-weak (nontrivial, dev kume)")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("OMR")

    r1_g, r1_c = zip(*run1_corr)
    ax2.plot(r1_g, r1_c, color=MAGENTA, marker="o", markersize=3, label="az_run1_long (cevrimdisi hesap, final kume)")
    r2_g = sorted(run2_corr_by_games)
    ax2.plot(r2_g, [run2_corr_by_games[g] for g in r2_g], color=ORANGE, marker="o", markersize=3,
              label="az_run2_long (egitim sirasinda loglanan, dev kume)")
    ax2.axhline(0.0, color=INK_MUTED, linewidth=1, linestyle=":")
    ax2.set_ylabel("deger - sonuc korelasyonu (Pearson r)")
    ax2.set_title("Value-outcome korelasyonu")

    for ax in (ax1, ax2):
        ax.set_xlabel("self-play oyun sayisi")
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Vaka calismasi: compute_z isaret hatasi (az_run1_long) vs duzeltilmis (az_run2_long)", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_3_game_length(out_path: Path = FIGURES_DIR / "selfplay_game_length.png") -> None:
    """Self-play avg_game_length over training for az_run1_long,
    az_run2_long, td_cnn_run1 -- hypothesis: a strengthening agent plays
    longer games (fewer early blunders, more contested endgames)."""
    fig, ax = new_figure()
    for name, run_dir, color in (
        ("az_run1_long (hatali)", "runs/az_run1_long", MAGENTA),
        ("az_run2_long (duzeltilmis)", "runs/az_run2_long", ORANGE),
        ("td_cnn_run1", "runs/td_cnn_run1", BLUE),
    ):
        rows = _read_metrics_rows(run_dir)
        ax.plot(
            [int(r["games_played"]) for r in rows],
            [float(r["avg_game_length"]) for r in rows],
            color=color, marker="o", markersize=3, label=name,
        )
    ax.set_xlabel("self-play oyun sayisi")
    ax.set_ylabel("ortalama oyun uzunlugu (hamle)")
    ax.set_title("Self-play oyun uzunlugu, egitim boyunca")
    ax.legend(fontsize=8)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_4_search_scaling(
    in_csv: Path = Path("runs/m6/search_scaling.csv"), out_path: Path = FIGURES_DIR / "search_scaling.png"
) -> None:
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    families = {
        "td_cnn_alphabeta": ("TD-CNN + alpha-beta", BLUE, "o"),
        "az_mcts": ("AZ + MCTS", ORANGE, "s"),
        "minimax": ("Minimax (elle yazilmis deger fonksiyonu)", YELLOW, "^"),
    }
    fig, ax = new_figure(figsize=(8, 5.5))
    for family, (label, color, marker) in families.items():
        pts = sorted((r for r in rows if r["family"] == family), key=lambda r: float(r["ms_per_move"]))
        if not pts:
            continue
        xs = [max(float(r["ms_per_move"]), 1e-3) for r in pts]
        ys = [float(r["omr_weak_nontrivial"]) for r in pts]
        ax.plot(xs, ys, marker=marker, color=color, label=label, linewidth=1.5)
        for r, x, y in zip(pts, xs, ys):
            ax.annotate(r["param"], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_xlabel("ms / hamle (log olcek)")
    ax.set_ylabel("OMR-weak (nontrivial, final kume)")
    ax.set_title("Arama butcesi olcekleme: dogruluk vs hamle basi sure")
    ax.set_ylim(0.6, 1.0)
    ax.legend(loc="lower right", fontsize=8)
    fig.text(
        0.5, -0.02,
        "Not: AZ sureleri tek-agac/batch'siz Python MCTS'ten -- gosterilen egri YONTEMİN degil UYGULAMANIN hizini yansitir.",
        ha="center", fontsize=7, color=INK_MUTED,
    )
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_5_vs_solver_stacked_bar(
    in_csv: Path = Path("runs/m6/tournament/vs_solver.csv"), out_path: Path = FIGURES_DIR / "vs_solver.png"
) -> None:
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    rows.sort(key=lambda r: -(int(r["win"]) / max(1, int(r["win"]) + int(r["draw"]) + int(r["loss"]))))
    names = [r["agent"] for r in rows]
    n = [int(r["win"]) + int(r["draw"]) + int(r["loss"]) for r in rows]
    wins = [int(r["win"]) / ni for r, ni in zip(rows, n)]
    draws = [int(r["draw"]) / ni for r, ni in zip(rows, n)]
    losses = [int(r["loss"]) / ni for r, ni in zip(rows, n)]

    fig, ax = new_figure(figsize=(9, 5.5))
    x = np.arange(len(names))
    ax.bar(x, wins, color=STATUS_GOOD, label="galibiyet")
    ax.bar(x, draws, bottom=wins, color=STATUS_WARNING, label="beraberlik")
    bottoms2 = [w + d for w, d in zip(wins, draws)]
    ax.bar(x, losses, bottom=bottoms2, color=STATUS_CRITICAL, label="maglubiyet")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("oran")
    ax.set_title(f"Solver'a karsi 1. oyuncu olarak (n={n[0]} oyun/ajan)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_6_elo_and_heatmap(
    in_csv: Path = Path("runs/m7/elo_corrected.csv"), out_path: Path = FIGURES_DIR / "elo_point_ci.png"
) -> None:
    """The pairwise heatmap itself is produced by analyze_tournament.py
    (reports/figures/pairwise_heatmap.png); this is the companion Elo
    point+CI plot."""
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    rows.sort(key=lambda r: -float(r["elo"]))
    names = [r["agent"] for r in rows]
    elo = [float(r["elo"]) for r in rows]
    lo = [float(r["ci_lo"]) if r["ci_lo"] else float(r["elo"]) for r in rows]
    hi = [float(r["ci_hi"]) if r["ci_hi"] else float(r["elo"]) for r in rows]
    err_lo = [e - l for e, l in zip(elo, lo)]
    err_hi = [h - e for e, h in zip(elo, hi)]

    fig, ax = new_figure(figsize=(8, 6))
    y = np.arange(len(names))
    colors = [color_for(n) for n in names]
    ax.errorbar(elo, y, xerr=[err_lo, err_hi], fmt="o", ecolor=INK_MUTED, elinewidth=1.5, capsize=3, markersize=0)
    for yi, (e, c) in enumerate(zip(elo, colors)):
        ax.scatter([e], [yi], color=c, s=60, zorder=3, edgecolor=INK_PRIMARY, linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Elo (random = 0 sabit; prior=1 sanal beraberlik, 1000 bootstrap %95 GA)")
    ax.set_title("Duzeltilmis Elo siralama")
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_7_threat_phase(
    in_csv: Path = Path("runs/m7/threat_phase_crosstab.csv"), out_path: Path = FIGURES_DIR / "threat_phase.png"
) -> None:
    """Grouped bars (phase on x, a few threat groups as bars) with Wilson
    CI error bars, faceted by two agents chosen to contrast the
    no_threat/phase confound: heuristic (biggest no_threat gap in the raw
    M6 threat table) vs td_cnn_d1 (much smaller gap)."""
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    agents = ["heuristic", "td_cnn_d1"]
    groups = ["no_threat", "p1_any", "p2_any"]
    phases = ["opening", "midgame", "endgame"]
    group_colors = {"no_threat": INK_MUTED, "p1_any": BLUE, "p2_any": ORANGE}

    fig, axes = plt.subplots(1, len(agents), figsize=(11, 5), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    width = 0.25
    for ax, agent in zip(axes, agents):
        ax.set_facecolor("#fcfcfb")
        by_key = {(r["agent"], r["group"], r["phase"]): r for r in rows}
        x = np.arange(len(phases))
        for gi, group in enumerate(groups):
            ys, lo_err, hi_err = [], [], []
            for phase in phases:
                r = by_key.get((agent, group, phase))
                y = float(r["omr_weak_nontrivial"]) if r and r["omr_weak_nontrivial"] else 0.0
                lo = float(r["ci_lo"]) if r and r["ci_lo"] else y
                hi = float(r["ci_hi"]) if r and r["ci_hi"] else y
                ys.append(y)
                lo_err.append(y - lo)
                hi_err.append(hi - y)
            ax.bar(x + (gi - 1) * width, ys, width, color=group_colors[group], label=group,
                   yerr=[lo_err, hi_err], capsize=2, error_kw={"elinewidth": 1})
        ax.set_xticks(x)
        ax.set_xticklabels(phases, fontsize=8)
        ax.set_title(agent, fontsize=10)
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("OMR-weak (nontrivial), Wilson %95 GA")
    axes[0].set_ylim(0, 1.05)
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Tehdit varligi x oyun asamasi (confound ayrimi)", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_8_td_linear_weights(out_path: Path = FIGURES_DIR / "td_linear_weights.png") -> None:
    device = default_device()
    ckpts = list_checkpoints("runs/td_linear_run1")
    ckpt = torch.load(ckpts[-1], map_location=device, weights_only=False)
    net = build_net(ckpt["arch"])
    net.load_state_dict(ckpt["model_state"])
    learned = net.linear.weight.detach().cpu().view(-1).tolist()
    hand_set = [MINIMAX_WEIGHTS[n] for n in FEATURE_NAMES]

    fig, ax = new_figure(figsize=(10, 5.5))
    x = np.arange(len(FEATURE_NAMES))
    width = 0.38
    ax.bar(x - width / 2, hand_set, width, color=YELLOW, label="minimax (elle verilmis)")
    ax.bar(x + width / 2, learned, width, color=AQUA, label="td_linear (ogrenilmis, son checkpoint)")
    ax.axhline(0.0, color=INK_MUTED, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURE_NAMES, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("agirlik")
    ax.set_title("TD-linear: ogrenilen agirliklar vs elle verilmis (minimax)")
    ax.legend(fontsize=8)
    save(fig, out_path)
    print(f"saved: {out_path}")


FIGURES = {
    1: fig_1_learning_curves,
    2: fig_2_buggy_vs_fixed_case_study,
    3: fig_3_game_length,
    4: fig_4_search_scaling,
    5: fig_5_vs_solver_stacked_bar,
    6: fig_6_elo_and_heatmap,
    7: fig_7_threat_phase,
    8: fig_8_td_linear_weights,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="M7: report figures")
    parser.add_argument("--only", type=int, default=None, choices=sorted(FIGURES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    todo = [args.only] if args.only else sorted(FIGURES)
    for i in todo:
        if args.smoke and i == 2:
            fig_2_buggy_vs_fixed_case_study(out_path=Path("runs/m7_smoketest/case_study_az_bug.png"), smoke=True)
            continue
        if args.smoke and i in (1, 3, 4, 5, 6, 7, 8):
            print(f"fig {i}: smoke mode skips (needs real M6/M7 run outputs on disk)")
            continue
        FIGURES[i]()


if __name__ == "__main__":
    main()
