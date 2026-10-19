"""M7 Bolum 4: the 8 report figures (reports/figures/, 300 dpi).

Each fig_N function is independently callable/testable; main() builds all
8 (or just --only N). Uses scripts/plotting_common.py for a palette that's
consistent across every figure (same agent -> same shade everywhere), and
reads only already-produced M6/M7 outputs plus a handful of cheap offline
recomputations -- no retraining, no new self-play/search runs.

Wall-clock note: both training loops' logged elapsed_s/elapsed_total_s
columns exclude periodic evaluation time (confirmed in
c4.eval.checkpoints.checkpoint_elapsed_seconds's docstring), so every
wall-clock axis/number in this project uses that function (filesystem
mtimes) as the single source of truth instead.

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
from c4.agents.minimax_agent import MinimaxAgent  # noqa: E402
from c4.agents.td_agent import default_device  # noqa: E402
from c4.agents.td_net import build_net  # noqa: E402
from c4.board import Board  # noqa: E402
from c4.eval.checkpoints import checkpoint_elapsed_seconds, checkpoint_games, list_checkpoints, pick_dense_then_sparse  # noqa: E402
from c4.eval.metrics import evaluate_omr  # noqa: E402
from c4.eval.splits import load_split  # noqa: E402
from scripts.cache_per_position import batched_az_select_moves  # noqa: E402
from scripts.exp_td_linear_diag import FEATURE_NAMES, MINIMAX_WEIGHTS  # noqa: E402
from scripts.plotting_common import (  # noqa: E402
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    STATUS_CRITICAL,
    STATUS_GOOD,
    STATUS_WARNING,
    color_for,
    new_figure,
    save,
)

FIGURES_DIR = Path("reports/figures")
OPEN_FEATURES = ["my_open2", "my_open3", "opp_open2", "opp_open3"]
COLUMN_FEATURES = [f for f in FEATURE_NAMES if f not in OPEN_FEATURES]


def _read_metrics_rows(run_dir) -> list[dict]:
    with (Path(run_dir) / "metrics.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _wallclock_minutes(run_dir, games_played: list[int]) -> list[float]:
    """Minutes-since-start for each games_played value, from checkpoint
    file mtimes (the one consistent wall-clock source -- see module
    docstring)."""
    elapsed = checkpoint_elapsed_seconds(run_dir)
    return [elapsed[g] / 60.0 for g in games_played]


def _minimax6_dev_omr(testset_dev: list[dict], cache_path: Path = Path("runs/m7/minimax6_dev_omr.txt")) -> float:
    """minimax6's OMR-weak (nontrivial) on the dev split -- cached (a
    single fixed-depth minimax pass over 1000 positions, ~40s; not worth
    recomputing on every figure regeneration)."""
    if cache_path.exists():
        return float(cache_path.read_text(encoding="utf-8").strip())
    agent = MinimaxAgent(depth=6, seed=0, name="minimax6")
    res = evaluate_omr(agent, testset_dev)
    value = res["omr_weak_nontrivial"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(str(value), encoding="utf-8")
    return value


def fig_1_learning_curves(out_path: Path = FIGURES_DIR / "learning_curves.png") -> None:
    """OMR-weak (nontrivial) vs self-play oyunu, iki panelde (oyun sayisi,
    duvar saati dakika -- log olcek). Ucu de dev kumede (n=1000) izlendi.
    Duvar saati, checkpoint dosyalarinin mtime'indan hesaplanir (bkz.
    checkpoint_elapsed_seconds) -- her iki egitim dongusunun kendi
    loglari degerlendirme suresini disarida birakiyor, mtime tek tutarli
    kaynak."""
    td_cnn = _read_metrics_rows("runs/td_cnn_run1")
    td_linear = _read_metrics_rows("runs/td_linear_run1")
    az = _read_metrics_rows("runs/az_run2_long")

    series = [
        ("td_cnn", "runs/td_cnn_run1", td_cnn, "omr_weak_nontrivial", color_for("td_cnn_d1")),
        ("td_linear", "runs/td_linear_run1", td_linear, "omr_weak_nontrivial", color_for("td_linear")),
        ("az (MCTS, sims=50)", "runs/az_run2_long", az, "omr_weak_nontrivial_mcts", color_for("az_s50")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    for name, run_dir, rows, field, color in series:
        games = [int(r["games_played"]) for r in rows]
        y = [float(r[field]) for r in rows]
        ax1.plot(games, y, color=color, marker="o", markersize=3, label=name)
        ax2.plot(_wallclock_minutes(run_dir, games), y, color=color, marker="o", markersize=3, label=name)

    dev = load_split("data/testset_v1.jsonl", split="dev")
    mm6 = _minimax6_dev_omr(dev)
    ax1.axhline(mm6, color=color_for("minimax6"), linestyle="--", linewidth=1.3)
    ax1.annotate(
        f"minimax6 (dev kume) = {mm6:.3f}", (ax1.get_xlim()[1] * 0.98, mm6), ha="right", va="bottom",
        fontsize=7.5, color=color_for("minimax6"),
    )

    ax1.set_xlabel("self-play oyun sayısı")
    ax2.set_xlabel("duvar saati, dakika (log ölçek)")
    ax2.set_xscale("log")
    for ax in (ax1, ax2):
        ax.set_ylabel("OMR-weak (nontrivial, dev küme [0.7, 1.0])")
        ax.set_ylim(0.7, 1.0)
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_title("Oyun sayısına göre")
    ax2.set_title("Duvar saatine göre (mtime tabanlı)")
    ax1.legend(fontsize=8, loc="lower right")
    fig.suptitle("Öğrenme eğrileri (td_cnn, td_linear, az_run2_long) -- dev küme (n=1000)", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def _final_split_omr_and_corr_series(run_dir: str, testset_final: list[dict], device, n_checkpoints: int) -> list[dict]:
    """OMR-weak/strong (nontrivial) AND value/outcome correlation, both on
    the SAME final split (n=4000), computed offline per checkpoint --
    avoids mixing the dev-split OMR metrics.csv logs with a final-split
    correlation (the bug this figure used to have). AZ's OMR uses the
    batched multi-tree MCTS search (same mechanism as
    scripts/cache_per_position.py) so a 15-checkpoint x 2-run sweep over
    4000 positions stays a cheap offline computation, not a new
    experiment."""
    ckpts = pick_dense_then_sparse(list_checkpoints(run_dir), n_checkpoints)
    boards = [Board.from_moves(r["moves"]) for r in testset_final]
    rows = []
    for ckpt_path in ckpts:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        net = AZNet(channels=cfg.get("channels", 64), res_blocks=cfg.get("res_blocks", 5)).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()

        corr = value_outcome_correlation(net, device, testset_final)
        moves = batched_az_select_moves(net, device, boards, sims=cfg.get("eval_sims", 50), c_puct=cfg.get("c_puct", 2.0), seed=0)
        weak_hits = weak_n = 0
        for rec, move in zip(testset_final, moves):
            legal_scores = [s for s in rec["scores"] if s is not None]
            true_sign = (max(legal_scores) > 0) - (max(legal_scores) < 0)
            chosen = rec["scores"][move]
            chosen_sign = (chosen > 0) - (chosen < 0)
            trivial = all(((s > 0) - (s < 0)) == true_sign for s in legal_scores)
            if not trivial:
                weak_n += 1
                weak_hits += int(chosen_sign == true_sign)

        games = checkpoint_games(ckpt_path)
        rows.append(
            {
                "games_played": games,
                "omr_weak_nontrivial": weak_hits / weak_n if weak_n else None,
                "value_outcome_corr": corr,
            }
        )
        print(f"{run_dir} games={games}: omr_weak_nt={rows[-1]['omr_weak_nontrivial']} corr={corr}")
    return rows


def fig_2_buggy_vs_fixed_case_study(
    out_path: Path = FIGURES_DIR / "case_study_az_bug.png",
    n_checkpoints: int = 15,
    smoke: bool = False,
    cache_csv: Path = Path("runs/m7/case_study_final_split.csv"),
) -> None:
    """az_run1_long (compute_z isaret hatasi) vs az_run2_long
    (duzeltilmis): OMR ve deger/sonuc korelasyonu, IKISI DE final kumede
    (n=4000), checkpoint'lerden cevrimdisi hesaplanmis -- dev/final
    karisikligi yok. Sonuc runs/m7/case_study_final_split.csv'ye
    onbelleklenir (ayni checkpoint seti icin tekrar hesaplanmaz)."""
    device = default_device()

    if smoke:
        testset = load_split("data/testset_smoke.jsonl", split="all")[:30]
        run1_rows = _final_split_omr_and_corr_series("runs/az_run1_long", testset, device, 2)
        run2_rows = _final_split_omr_and_corr_series("runs/az_run2_long", testset, device, 2)
    elif cache_csv.exists():
        all_rows = list(csv.DictReader(cache_csv.open(encoding="utf-8")))
        run1_rows = [r for r in all_rows if r["run"] == "az_run1_long"]
        run2_rows = [r for r in all_rows if r["run"] == "az_run2_long"]
        run1_rows = [{"games_played": int(r["games_played"]), "omr_weak_nontrivial": float(r["omr_weak_nontrivial"]), "value_outcome_corr": float(r["value_outcome_corr"])} for r in run1_rows]
        run2_rows = [{"games_played": int(r["games_played"]), "omr_weak_nontrivial": float(r["omr_weak_nontrivial"]), "value_outcome_corr": float(r["value_outcome_corr"])} for r in run2_rows]
    else:
        testset = load_split("data/testset_v1.jsonl", split="final")
        run1_rows = _final_split_omr_and_corr_series("runs/az_run1_long", testset, device, n_checkpoints)
        run2_rows = _final_split_omr_and_corr_series("runs/az_run2_long", testset, device, n_checkpoints)
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        with cache_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run", "games_played", "omr_weak_nontrivial", "value_outcome_corr"])
            writer.writeheader()
            for r in run1_rows:
                writer.writerow({"run": "az_run1_long", **r})
            for r in run2_rows:
                writer.writerow({"run": "az_run2_long", **r})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    c1, c2 = color_for("az_run1_long"), color_for("az_run2_long")
    ax1.plot([r["games_played"] for r in run1_rows], [r["omr_weak_nontrivial"] for r in run1_rows],
              color=c1, marker="o", markersize=3, label="az_run1_long (hatalı, işaret hatası)")
    ax1.plot([r["games_played"] for r in run2_rows], [r["omr_weak_nontrivial"] for r in run2_rows],
              color=c2, marker="o", markersize=3, label="az_run2_long (düzeltilmiş)")
    ax1.set_ylabel("OMR-weak (nontrivial, final küme n=4000)")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("OMR (final küme)")

    ax2.plot([r["games_played"] for r in run1_rows], [r["value_outcome_corr"] for r in run1_rows],
              color=c1, marker="o", markersize=3, label="az_run1_long (hatalı)")
    ax2.plot([r["games_played"] for r in run2_rows], [r["value_outcome_corr"] for r in run2_rows],
              color=c2, marker="o", markersize=3, label="az_run2_long (düzeltilmiş)")
    ax2.axhline(0.0, color=INK_MUTED, linewidth=1, linestyle=":")
    ax2.set_ylabel("değer - sonuç korelasyonu (Pearson r, final küme)")
    ax2.set_title("Değer-sonuç korelasyonu (final küme)")

    for ax in (ax1, ax2):
        ax.set_xlabel("self-play oyun sayısı")
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("Vaka çalışması: compute_z işaret hatası (az_run1_long) vs düzeltilmiş (az_run2_long) -- ikisi de final kümede", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_3_game_length(out_path: Path = FIGURES_DIR / "selfplay_game_length.png") -> None:
    """Self-play ortalama oyun uzunluğu, eğitim boyunca -- az_run1_long,
    az_run2_long, td_cnn_run1."""
    fig, ax = new_figure()
    for name, run_dir in (
        ("az_run1_long (hatalı)", "runs/az_run1_long"),
        ("az_run2_long (düzeltilmiş)", "runs/az_run2_long"),
        ("td_cnn_run1", "runs/td_cnn_run1"),
    ):
        rows = _read_metrics_rows(run_dir)
        ax.plot(
            [int(r["games_played"]) for r in rows],
            [float(r["avg_game_length"]) for r in rows],
            color=color_for(name.split(" ")[0]), marker="o", markersize=3, label=name,
        )
    ax.set_xlabel("self-play oyun sayısı")
    ax.set_ylabel("ortalama oyun uzunluğu (hamle)")
    ax.set_title("Self-play oyun uzunluğu, eğitim boyunca")
    ax.legend(fontsize=8)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_4_search_scaling(
    in_csv: Path = Path("runs/m6/search_scaling.csv"), out_path: Path = FIGURES_DIR / "search_scaling.png"
) -> None:
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    families = {
        "td_cnn_alphabeta": ("TD-CNN + alpha-beta", color_for("td_cnn_d1"), "o"),
        "az_mcts": ("AZ + MCTS", color_for("az_s50"), "s"),
        "minimax": ("Minimax (elle yazılmış değer fonksiyonu)", color_for("minimax4"), "^"),
    }
    fig, ax = new_figure(figsize=(8.5, 5.8))
    for family, (label, color, marker) in families.items():
        pts = sorted((r for r in rows if r["family"] == family), key=lambda r: float(r["ms_per_move"]))
        if not pts:
            continue
        xs = [max(float(r["ms_per_move"]), 1e-3) for r in pts]
        ys = [float(r["omr_weak_nontrivial"]) for r in pts]
        ax.plot(xs, ys, marker=marker, color=color, label=label, linewidth=1.5)
        # Alternate the label offset up/down per point so adjacent labels
        # (close in both ms/move and OMR, e.g. az sims=100/200/400) don't overlap.
        for i, (r, x, y) in enumerate(zip(pts, xs, ys)):
            dy = 8 if i % 2 == 0 else -12
            ax.annotate(r["param"], (x, y), textcoords="offset points", xytext=(4, dy), fontsize=7, color=INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_xlabel("ms / hamle (log ölçek)")
    ax.set_ylabel("OMR-weak (nontrivial, final küme)")
    ax.set_title("Arama bütçesi ölçekleme: doğruluk vs hamle başı süre")
    ax.set_ylim(0.78, 0.95)
    ax.legend(loc="lower right", fontsize=8)
    fig.text(
        0.5, -0.02,
        "Not: AZ süreleri tek-ağaç/batch'siz Python MCTS'ten -- gösterilen eğri YÖNTEMİN değil UYGULAMANIN hızını yansıtır.",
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
    ax.bar(x, losses, bottom=bottoms2, color=STATUS_CRITICAL, label="mağlubiyet")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("oran")
    ax.set_title(f"Solver'a karşı 1. oyuncu olarak (n={n[0]} oyun/ajan)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_6_elo_and_heatmap(
    in_csv: Path = Path("runs/m7/elo_corrected.csv"), out_path: Path = FIGURES_DIR / "elo_point_ci.png"
) -> None:
    """İkili karşılaşma ısı haritasının kendisi analyze_tournament.py
    tarafından üretiliyor (reports/figures/pairwise_heatmap.png, Elo
    sırasına göre dizilmiş); bu fonksiyon o grafiğin eşlik eden Elo
    nokta+GA grafiği."""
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
    ax.set_title("Düzeltilmiş Elo sıralaması")
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_7_threat_phase(
    in_csv: Path = Path("runs/m7/threat_phase_crosstab.csv"), out_path: Path = FIGURES_DIR / "threat_phase.png"
) -> None:
    """Gruplu çubuklar (x=aşama, çubuklar=tehdit grubu), Wilson GA hata
    çubuklu, 4 panel: heuristic, minimax6, td_cnn_d1, az_s50."""
    rows = list(csv.DictReader(in_csv.open(encoding="utf-8")))
    agents = ["heuristic", "minimax6", "td_cnn_d1", "az_s50"]
    groups = ["no_threat", "p1_any", "p2_any"]
    phases = ["opening", "midgame", "endgame"]
    group_colors = {"no_threat": INK_MUTED, "p1_any": color_for("td_cnn_d1"), "p2_any": color_for("az_s50")}

    fig, axes = plt.subplots(1, len(agents), figsize=(16, 5), sharey=True)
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
    fig.suptitle("Tehdit varlığı x oyun aşaması (confound ayrımı)", y=1.02)
    save(fig, out_path)
    print(f"saved: {out_path}")


def fig_8_td_linear_weights(
    out_path: Path = FIGURES_DIR / "td_linear_weights.png", table_csv: Path = Path("reports/tables/td_linear_weights.csv")
) -> None:
    """İki panel -- (a) 'open' özellikleri, (b) sütun ağırlıkları -- her
    seri kendi max |değer|'ine göre normalize edilmiş (göreli ağırlık),
    şekiller karşılaştırılabilir olsun diye. Ham değerler ayrı bir
    tabloya yazılır (reports/tables/td_linear_weights.csv)."""
    device = default_device()
    ckpts = list_checkpoints("runs/td_linear_run1")
    ckpt = torch.load(ckpts[-1], map_location=device, weights_only=False)
    net = build_net(ckpt["arch"])
    net.load_state_dict(ckpt["model_state"])
    learned = dict(zip(FEATURE_NAMES, net.linear.weight.detach().cpu().view(-1).tolist()))
    hand_set = MINIMAX_WEIGHTS

    table_csv.parent.mkdir(parents=True, exist_ok=True)
    with table_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "minimax_hand_set", "td_linear_learned"])
        writer.writeheader()
        for feat in FEATURE_NAMES:
            writer.writerow({"feature": feat, "minimax_hand_set": hand_set[feat], "td_linear_learned": learned[feat]})
    print(f"saved: {table_csv}")

    def normalize(feats):
        hs = [hand_set[f] for f in feats]
        ln = [learned[f] for f in feats]
        hs_max = max(abs(v) for v in hs) or 1.0
        ln_max = max(abs(v) for v in ln) or 1.0
        return [v / hs_max for v in hs], [v / ln_max for v in ln]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1, 1.6]})
    fig.patch.set_facecolor("#fcfcfb")
    for ax, feats, title in ((ax1, OPEN_FEATURES, "'open' özellikleri"), (ax2, COLUMN_FEATURES, "sütun ağırlıkları")):
        ax.set_facecolor("#fcfcfb")
        hs_norm, ln_norm = normalize(feats)
        x = np.arange(len(feats))
        width = 0.38
        ax.bar(x - width / 2, hs_norm, width, color=color_for("minimax4"), label="minimax (elle verilmiş)")
        ax.bar(x + width / 2, ln_norm, width, color=color_for("td_linear"), label="td_linear (öğrenilmiş)")
        ax.axhline(0.0, color=INK_MUTED, linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(feats, rotation=60, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.4, color="#e1e0d9")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylabel("göreli ağırlık (kendi |maks|'ına bölünmüş)")
    ax1.legend(fontsize=8, loc="upper left")
    fig.suptitle("TD-linear: öğrenilen ağırlıklar vs elle verilmiş (minimax) -- normalize edilmiş, şekil karşılaştırması", y=1.02)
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
