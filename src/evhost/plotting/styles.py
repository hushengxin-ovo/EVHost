"""Axis and legend styling utilities."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.legend import Legend


def style_axis(
    ax: Axes,
    grid: bool = True,
    grid_axis: str = "y",
    facecolor: str = "white",
    spine_color: str = "#2b2b2b",
    axis_linewidth: float = 0.5,
    grid_linewidth: float = 0.4,
    grid_alpha: float = 0.22,
    text_color: str = "black",
    major_tick_width: float = 0.5,
    minor_tick_width: float = 0.35,
    major_tick_length: float = 2.0,
    minor_tick_length: float = 1.2,
    tick_font_size: int = 6,
) -> None:
    """Apply standard axis styling for publication-quality figures."""
    ax.set_facecolor(facecolor)

    if grid:
        ax.grid(
            axis=grid_axis,
            alpha=grid_alpha,
            linestyle="--",
            linewidth=grid_linewidth,
            color=text_color,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(spine_color)
    ax.spines["bottom"].set_color(spine_color)
    ax.spines["left"].set_linewidth(axis_linewidth)
    ax.spines["bottom"].set_linewidth(axis_linewidth)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=tick_font_size,
        colors=text_color,
        width=major_tick_width,
        length=major_tick_length,
        direction="in",
    )
    ax.tick_params(
        axis="both",
        which="minor",
        colors=text_color,
        width=minor_tick_width,
        length=minor_tick_length,
        direction="in",
    )


def create_legend(
    ax: Axes,
    loc: str = "upper center",
    bbox_to_anchor: tuple[float, float] = (0.5, 1.12),
    ncol: int = 3,
    frameon: bool = False,
    fontsize: int = 6,
    handlelength: float = 1.0,
    handletextpad: float = 0.5,
    columnspacing: float = 0.8,
    **kwargs,
) -> Legend:
    """Create a standardized legend with publication-quality settings."""
    return ax.legend(
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        ncol=ncol,
        frameon=frameon,
        fontsize=fontsize,
        handlelength=handlelength,
        handletextpad=handletextpad,
        columnspacing=columnspacing,
        **kwargs,
    )
