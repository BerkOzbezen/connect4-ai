"""Shared color palette and style helpers for every M7 figure, so the same
agent always gets the same color across every chart in the report.

Palette: family hue (AZ=orange, TD=blue, minimax=amber/yellow,
heuristic/random=gray) from the dataviz skill's validated 8-slot
categorical order, with per-config *shade* within each family (dark =
strongest/deepest config, light = weakest/shallowest) -- following the
skill's sequential-ramp pattern (one hue, light to dark) rather than
inventing a new hue per config, since a 9th-plus series should never be a
generated hue. TD's three shades are literally that ramp's steps 600/450/
250 from palette.md; AZ/minimax shades are hand-picked at matching
lightness spacing (the skill only spells out the blue ramp).

Font: explicitly DejaVu Sans (matplotlib's bundled default, but set
explicitly so it's never silently swapped) -- it covers the full Turkish
alphabet (sdfghjklş ğ ı İ ö ü ç), unlike some system sans fonts.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# The validated 8-hue categorical order (light mode) -- family base hues.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)

# Status roles (reserved -- only ever used for win/draw/loss, never as a
# stand-in for "series N").
STATUS_GOOD = "#0ca30c"
STATUS_WARNING = "#fab219"
STATUS_CRITICAL = "#d03b3b"

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"

# Per-agent shade, dark (strongest/deepest config) -> light (weakest).
AGENT_COLOR = {
    # AZ family (orange ramp)
    "az_s200": "#b1480f",
    "az_run2_long": "#b1480f",  # same checkpoints az_s50/az_s200 are drawn from
    "az_s50": "#eb6834",
    "az@82dk": "#f3a06c",
    "az_s0": "#f8c7a6",
    "az_run1_long": MAGENTA,  # buggy run -- deliberately off-family to flag it
    # TD family (blue ramp -- literally palette.md's sequential steps 600/450/250)
    "td_cnn_d3": "#184f95",
    "td_cnn": "#184f95",
    "td_cnn_d1": "#2a78d6",
    "td_linear": "#86b6ef",
    # minimax family (amber/yellow ramp, dark=deep search -> light=shallow)
    "minimax6": "#a66c00",
    "minimax4": "#eda100",
    "minimax2": "#f7c766",
    # grays
    "heuristic": "#52514e",
    "random": "#b2b0a9",
    "solver": INK_PRIMARY,
}


def color_for(name: str) -> str:
    """Per-agent shade (see AGENT_COLOR); falls back to a muted gray for
    anything not explicitly listed."""
    if name in AGENT_COLOR:
        return AGENT_COLOR[name]
    if name.startswith("minimax"):
        return YELLOW
    if name == "td_linear":
        return AQUA
    if name.startswith("td_cnn"):
        return BLUE
    if "run1" in name:
        return MAGENTA
    if name.startswith("az"):
        return ORANGE
    return INK_MUTED


def style_axes(ax) -> None:
    ax.grid(True, alpha=0.4, color=GRIDLINE, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_MUTED)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK_PRIMARY)
    ax.yaxis.label.set_color(INK_PRIMARY)
    ax.title.set_color(INK_PRIMARY)


def new_figure(figsize=(8, 5.5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    style_axes(ax)
    return fig, ax


def save(fig, out_path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
