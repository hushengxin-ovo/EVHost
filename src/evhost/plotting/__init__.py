"""Shared plotting helpers used by EVHost analysis scripts."""

from .annotations import add_text_annotation, annotate_bars
from .colors import (
    ABLATION_COLORS,
    ACADEMIC_PALETTE,
    CLASSIFICATION_COLORS,
    ERROR_CATEGORY_COLORS,
    MODEL_COLORS,
    get_color_palette,
)
from .config import get_style_constants, setup_publication_style
from .save import save_figure_with_pdf, save_plot_with_pdf
from .scatter import add_jitter, scatter_with_diagonal
from .sizing import cm_to_inches, figure_size_from_cm, figure_size_from_cm_raw
from .styles import create_legend, style_axis

__all__ = [
    "ABLATION_COLORS",
    "ACADEMIC_PALETTE",
    "CLASSIFICATION_COLORS",
    "ERROR_CATEGORY_COLORS",
    "MODEL_COLORS",
    "add_jitter",
    "add_text_annotation",
    "annotate_bars",
    "cm_to_inches",
    "create_legend",
    "figure_size_from_cm",
    "figure_size_from_cm_raw",
    "get_color_palette",
    "get_style_constants",
    "save_figure_with_pdf",
    "save_plot_with_pdf",
    "scatter_with_diagonal",
    "setup_publication_style",
    "style_axis",
]
