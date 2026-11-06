"""Annotation and labeling utilities for plots."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.container import BarContainer


def annotate_bars(
    ax: Axes,
    bars: BarContainer,
    offset: float = 0.014,
    format_str: str = "{:.3f}",
    fontsize: int = 5,
    color: str = "black",
    rotation: float = 0,
    ha: str = "center",
    va: str = "bottom",
    **text_kwargs,
) -> None:
    """Add value labels on top of bars in a bar chart."""
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            format_str.format(height),
            ha=ha,
            va=va,
            fontsize=fontsize,
            rotation=rotation,
            color=color,
            **text_kwargs,
        )


def add_text_annotation(
    ax: Axes,
    text: str,
    x: float = 0.04,
    y: float = 0.96,
    transform=None,
    ha: str = "left",
    va: str = "top",
    fontsize: int = 6,
    color: str = "black",
    bbox: dict | None = None,
    **kwargs,
) -> None:
    """Add a text annotation box to a plot."""
    if transform is None:
        transform = ax.transAxes

    ax.text(
        x,
        y,
        text,
        transform=transform,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        bbox=bbox,
        **kwargs,
    )
