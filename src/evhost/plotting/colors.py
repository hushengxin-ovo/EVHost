"""Color palettes and schemes for publication-quality figures."""

from __future__ import annotations


ACADEMIC_PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#999999",
]

MODEL_COLORS = {
    "dnabert": "#0072B2",
    "vibe": "#56B4E9",
    "deepac": "#E69F00",
    "zoonotic_rank": "#CC79A7",
    "blast": "#999999",
    "kNN": "#F0E442",
    "BioMLP_Fusion": "#009E73",
    "BioMLP_Binary": "#D55E00",
}

ABLATION_COLORS = {
    "BioMLP Only": "#E69F00",
    "Embedding Only": "#0072B2",
    "BioMLP + Embedding": "#009E73",
}

ERROR_CATEGORY_COLORS = {
    "Both correct": "#999999",
    "EVHost correct": "#0072B2",
    "Baseline only correct": "#D55E00",
    "Both wrong": "#CC79A7",
}

CLASSIFICATION_COLORS = {
    "TP": "#009E73",
    "FP": "#D55E00",
    "TN": "#0072B2",
    "FN": "#CC79A7",
}


def get_color_palette(name: str) -> list | dict:
    """Get a named color palette or scheme."""
    palettes = {
        "academic": ACADEMIC_PALETTE,
        "models": MODEL_COLORS,
        "ablation": ABLATION_COLORS,
        "error_categories": ERROR_CATEGORY_COLORS,
        "classification": CLASSIFICATION_COLORS,
    }
    if name not in palettes:
        raise ValueError(f"Unknown palette: {name}. Available: {list(palettes.keys())}")
    return palettes[name]
