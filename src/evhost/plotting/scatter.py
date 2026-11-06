"""Scatter plot utilities."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes


def scatter_with_diagonal(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    diagonal_color: str = "#636363",
    diagonal_style: str = "--",
    diagonal_linewidth: float = 0.75,
    diagonal_zorder: int = 1,
    scatter_kwargs: dict | None = None,
) -> None:
    """Create a scatter plot with a diagonal reference line."""
    if scatter_kwargs is None:
        scatter_kwargs = {}

    scatter_defaults = {
        "s": 24,
        "edgecolor": "white",
        "linewidth": 0.35,
        "alpha": 0.88,
        "zorder": 3,
    }
    scatter_defaults.update(scatter_kwargs)

    axis_min = min(np.nanmin(x), np.nanmin(y))
    axis_max = max(np.nanmax(x), np.nanmax(y))
    axis_pad = (axis_max - axis_min) * 0.05

    ax.plot(
        [axis_min - axis_pad, axis_max + axis_pad],
        [axis_min - axis_pad, axis_max + axis_pad],
        color=diagonal_color,
        linestyle=diagonal_style,
        linewidth=diagonal_linewidth,
        zorder=diagonal_zorder,
    )

    ax.scatter(x, y, **scatter_defaults)


def add_jitter(
    values: np.ndarray,
    scale: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    """Add random jitter to data points for visualization."""
    rng = np.random.default_rng(seed)
    jitter = rng.normal(0, scale, size=len(values))
    return values + jitter
