"""Shared color palette and style helpers for every M7 figure, so the same
entity always gets the same color across every chart in the report.

Palette: the dataviz skill's validated 8-slot categorical order (passes
CVD + normal-vision separation on the adjacent-pairs gate for light mode,
see scripts/ dataviz skill's palette.md). There are more agent variants in
this project than categorical slots, so colors are assigned by *family*
(TD, AZ, minimax, ...) and individual configs within a family are told
apart by linestyle/marker/alpha instead of a new hue -- per the skill's
rule that a 9th series is never a generated hue.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# The validated 8-hue categorical order (light mode).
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

FAMILY_COLOR = {
    "random": RED,
    "heuristic": GREEN,
    "minimax": YELLOW,
    "td_linear": AQUA,
    "td_cnn": BLUE,
    "az": ORANGE,
    "az_buggy": MAGENTA,  # az_run1_long only -- visually flags "the bad run"
    "solver": INK_PRIMARY,
}


def color_for(name: str) -> str:
    """Family color for any agent name used in this project's reports."""
    if name == "random":
        return FAMILY_COLOR["random"]
    if name == "heuristic":
        return FAMILY_COLOR["heuristic"]
    if name.startswith("minimax"):
        return FAMILY_COLOR["minimax"]
    if name == "td_linear":
        return FAMILY_COLOR["td_linear"]
    if name.startswith("td_cnn"):
        return FAMILY_COLOR["td_cnn"]
    if "run1" in name:  # az_run1_long (buggy)
        return FAMILY_COLOR["az_buggy"]
    if name.startswith("az"):
        return FAMILY_COLOR["az"]
    if name == "solver":
        return FAMILY_COLOR["solver"]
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
