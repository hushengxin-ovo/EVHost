"""Matplotlib configuration for publication-quality figures."""

from __future__ import annotations

import matplotlib.pyplot as plt


def setup_publication_style(base_font_size: int = 6) -> None:
    """Configure matplotlib with publication-quality settings."""
    font_primary = "Arial"
    font_fallbacks = ["DejaVu Sans", "Liberation Sans", "sans-serif"]

    axis_label_size = base_font_size + 1
    title_font_size = base_font_size + 1
    tick_font_size = base_font_size
    legend_font_size = base_font_size

    axis_linewidth = 0.5
    major_tick_width = 0.5
    minor_tick_width = 0.35
    major_tick_length = 2.0
    minor_tick_length = 1.2

    figure_dpi = 300
    save_pad_inch = 0.02
    text_color = "black"

    plt.style.use("default")
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": font_primary,
        "font.sans-serif": font_fallbacks,
        "font.size": base_font_size,
        "axes.labelsize": axis_label_size,
        "axes.titlesize": title_font_size,
        "xtick.labelsize": tick_font_size,
        "ytick.labelsize": tick_font_size,
        "legend.fontsize": legend_font_size,
        "axes.linewidth": axis_linewidth,
        "xtick.major.width": major_tick_width,
        "ytick.major.width": major_tick_width,
        "xtick.minor.width": minor_tick_width,
        "ytick.minor.width": minor_tick_width,
        "xtick.major.size": major_tick_length,
        "ytick.major.size": major_tick_length,
        "xtick.minor.size": minor_tick_length,
        "ytick.minor.size": minor_tick_length,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": figure_dpi,
        "savefig.dpi": figure_dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": save_pad_inch,
        "text.color": text_color,
        "axes.labelcolor": text_color,
        "axes.titlecolor": text_color,
        "xtick.color": text_color,
        "ytick.color": text_color,
        "legend.labelcolor": text_color,
    })


def get_style_constants() -> dict:
    """Return common style constants used across plotting scripts."""
    return {
        "FACECOLOR": "white",
        "AX_FACE": "white",
        "SPINE_COLOR": "#2b2b2b",
        "GRID_LINEWIDTH": 0.4,
        "AXIS_LINEWIDTH": 0.5,
        "TEXT_COLOR": "black",
        "LABEL_COLOR": "black",
        "GRID_ALPHA": 0.22,
        "MAJOR_TICK_WIDTH": 0.5,
        "MINOR_TICK_WIDTH": 0.35,
        "MAJOR_TICK_LENGTH": 2.0,
        "MINOR_TICK_LENGTH": 1.2,
        "BASE_FONT_SIZE": 6,
        "TICK_FONT_SIZE": 6,
        "AXIS_LABEL_SIZE": 6,
        "TITLE_FONT_SIZE": 6,
        "LEGEND_FONT_SIZE": 6,
        "ANNOTATION_FONT_SIZE": 5,
        "BAR_WIDTH": 0.26,
    }
