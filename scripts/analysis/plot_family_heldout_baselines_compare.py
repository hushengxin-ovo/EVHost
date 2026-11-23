#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-model grouped bar charts: AUROC, AUPRC, F1, and Recall.

Reuses the orchestrator's matplotlib style while exporting PNG/SVG on an
explicit 98 mm-wide canvas.  The subplot geometry follows the reference
``probability_distributions`` panel: ``top=0.90`` and ``bottom=0.30``.
Thus the plotting Axes is about 44.3 mm tall on the 73.8 mm canvas, rather
than treating the full canvas height as the Axes height.  A fixed canvas is
required here because the
orchestrator's global ``savefig.bbox='tight'`` would otherwise crop the figure
and change its physical dimensions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Held-out families that are excluded from the comparison (mirrors the
# orchestrator's EXCLUDED_HELDOUT_FAMILIES in
# family_heldout_meanpool_fusion.py; kept in sync manually so this plotting
# helper stays free of the orchestrator's training dependencies).
EXCLUDED_HELDOUT_FAMILIES = {"Coronaviridae", "Togaviridae"}

# Axes styling constants and helper (mirrors the orchestrator's values).
TEXT_COLOR = "black"
GRID_LINEWIDTH = 0.5
GRID_ALPHA = 0.22
AXIS_LINEWIDTH = 0.5
MAJOR_TICK_WIDTH = 0.5
MAJOR_TICK_LENGTH = 2.0


def style_axes(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_linewidth(AXIS_LINEWIDTH)
    ax.spines["bottom"].set_linewidth(AXIS_LINEWIDTH)
    ax.spines["left"].set_color(TEXT_COLOR)
    ax.spines["bottom"].set_color(TEXT_COLOR)
    ax.tick_params(
        axis="both",
        which="major",
        width=MAJOR_TICK_WIDTH,
        length=MAJOR_TICK_LENGTH,
        colors=TEXT_COLOR,
    )
    ax.set_axisbelow(True)

# Publication-oriented figure contract for this quantitative comparison grid.
# All body, tick, axis, title, and legend text is 7 pt on a 152 mm-wide
# canvas; see the module docstring of the upstream pipeline for the history.
FONT_SIZE = 7
TARGET_WIDTH_MM = 152.0
TARGET_HEIGHT_MM = 65.0
TOP_FRACTION = 0.90
# 45-degree rotated long family names (e.g. "Paramyxoviridae", 15 chars at
# 7 pt) need more room than a 44.28 mm Axes leaves at the bottom; 16.25 mm
# keeps the longest label intact on the fixed 65 mm canvas.
BOTTOM_FRACTION = 0.25
AXES_HEIGHT_MM = (TOP_FRACTION - BOTTOM_FRACTION) * TARGET_HEIGHT_MM
MM_PER_INCH = 25.4
PNG_DPI = 300.2
plt.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    # Mathtext subscripts otherwise fall back to the DejaVu math fonts, which
    # render with visibly different letterforms from the Arial body text.
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

# Plain-text legend labels. The mathtext subscript form
# ("BERT-infect$_{\\mathrm{DNABERT}}$") renders every glyph as a separately
# positioned object in SVG/PDF exports, which makes those labels effectively
# uneditable in vector editors. Plain text keeps each label one continuous,
# Arial-typeset word.
LEGEND_LABELS = {
    "ours": "EVHost",
    "dnabert": "BERT-infect DNABERT",
    "vibe": "BERT-infect ViBE",
    "deepac": "DeePaC_vir",
    "zoonotic_rank": "zoonotic rank",
    "blast": "BLASTN",
    "knn": "kNN",
}
METHOD_COLORS = {
    "ours": "#D55E00",        # vermillion - reference
    "dnabert": "#0072B2",     # blue
    "vibe": "#56B4E9",        # sky blue
    "deepac": "#009E73",      # bluish green
    "zoonotic_rank": "#CC79A7",  # reddish purple
    "blast": "#E69F00",       # orange
    "knn": "#7F7F7F",         # neutral gray
}
METHOD_ORDER = [
    "ours", "dnabert", "vibe", "deepac",
    "zoonotic_rank", "blast", "knn",
]
PLOT_METRICS = [
    ("auc", "AUROC"),
    ("auprc", "AUPRC"),
    ("f1", "F1"),
    ("recall", "Recall"),
]


def plot_metric(
    long: pd.DataFrame,
    metric: str,
    label: str,
    out_dir: Path,
    prefix: str = "compare",
    title_suffix: str = "(all methods)",
):
    sub = long[["family", "method", metric]].dropna()
    if sub.empty:
        print(f"[WARN] no data for metric {metric}; skipping")
        return

    # Order families by the reference ("ours") value, descending.
    ours_vals = sub[sub["method"] == "ours"].set_index("family")[metric]
    fams = [f for f in ours_vals.sort_values(ascending=False).index.tolist()
            if f not in EXCLUDED_HELDOUT_FAMILIES]

    methods = METHOD_ORDER
    M = len(methods)
    width = 0.8 / M
    # Spread the family centers so adjacent method bars form visibly separate
    # groups at the compact reference Axes height.  The bar width and overall
    # figure width remain unchanged; only the inter-family whitespace grows.
    group_step = 1.28
    x = np.arange(len(fams), dtype=float) * group_step
    group_width = width * M

    maxfamchars = max((len(f) for f in fams), default=0)
    rotate = len(fams) >= 5 or maxfamchars >= 11
    # Use the physical export dimensions directly.  figure_size_from_cm()
    # intentionally applies the orchestrator's 0.80 scale factor and therefore
    # cannot be used when the requested Axes height must match the reference.
    fig, ax = plt.subplots(
        figsize=(TARGET_WIDTH_MM / MM_PER_INCH, TARGET_HEIGHT_MM / MM_PER_INCH)
    )

    # Light group bands and hairline dividers make the family boundaries
    # legible without adding another legend or increasing figure height.
    for gi, center in enumerate(x):
        if gi % 2 == 0:
            ax.axvspan(
                center - group_width / 2.0 - 0.06,
                center + group_width / 2.0 + 0.06,
                color="#F6F6F6",
                zorder=0,
            )
        if gi < len(x) - 1:
            boundary = (center + x[gi + 1]) / 2.0
            ax.axvline(boundary, color="#D5D5D5", linewidth=0.5, zorder=0)

    for i, meth in enumerate(methods):
        vals = []
        for f in fams:
            row = sub[(sub["family"] == f) & (sub["method"] == meth)]
            vals.append(float(row[metric].iloc[0]) if len(row) else np.nan)
        offset = x + (i - (M - 1) / 2.0) * width
        ax.bar(offset, vals, width, label=LEGEND_LABELS[meth],
               color=METHOD_COLORS[meth], edgecolor="none", zorder=2)

    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(fams, rotation=45 if rotate else 0,
                       ha="right" if rotate else "center", fontsize=FONT_SIZE)
    ax.set_ylabel(label, fontsize=FONT_SIZE, color=TEXT_COLOR)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=GRID_ALPHA, linestyle="--",
            linewidth=GRID_LINEWIDTH, color=TEXT_COLOR, zorder=1)
    ax.set_xlim(x[0] - group_step / 2.0, x[-1] + group_step / 2.0)
    ax.legend(
        frameon=False,
        fontsize=FONT_SIZE,
        ncol=1,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        labelspacing=0.7,
        handlelength=1.4,
        handletextpad=0.5,
    )
    fig.suptitle(f"Family-heldout future: {label} {title_suffix}",
                fontsize=FONT_SIZE, y=0.972)
    # Reserve enough of the fixed-width canvas for the long method labels;
    # with tight bounding-box export this space was added implicitly, but a
    # fixed 98 mm canvas must allocate it explicitly to avoid clipping.
    # Use the same 44.28 mm target Axes height as the reference panel and
    # place it with top=0.90 and matched bottom gap.
    fig.subplots_adjust(
        left=0.07,
        right=0.76,
        top=TOP_FRACTION,
        bottom=BOTTOM_FRACTION,
    )

    out = out_dir / f"{prefix}_{metric}.png"
    svg = out.with_suffix(".svg")
    pdf = out.with_suffix(".pdf")
    # Pass the full figure bbox explicitly to override the orchestrator's
    # global savefig.bbox='tight'.  This preserves the exact 98 x 73.8 mm canvas
    # in both raster and vector outputs instead of cropping it to the artists.
    canvas_bbox = matplotlib.transforms.Bbox.from_bounds(
        0.0, 0.0, *fig.get_size_inches()
    )
    fig.savefig(svg, bbox_inches=canvas_bbox, pad_inches=0, facecolor="white")
    print(f"[SAVE] {svg}")
    fig.savefig(
        out,
        dpi=PNG_DPI,
        bbox_inches=canvas_bbox,
        pad_inches=0,
        facecolor="white",
    )
    print(f"[SAVE] {out}")
    fig.savefig(pdf, bbox_inches=canvas_bbox, pad_inches=0, facecolor="white")
    print(f"[SAVE] {pdf}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Grouped-bar comparison of the family-heldout baselines.")
    parser.add_argument(
        "--metrics-csv",
        default="outputs/family_heldout_baselines_compare/all_metrics_long.csv",
        help="Long-format per-family per-method metrics table produced by the "
             "family_heldout_baselines_compare pipeline (all_metrics_long.csv).")
    parser.add_argument(
        "--out-dir", default="outputs/family_heldout_baselines_compare",
        help="Directory for the exported charts.")
    args = parser.parse_args()

    long_path = Path(args.metrics_csv)
    if not long_path.exists():
        raise FileNotFoundError(
            f"Metrics table not found: {long_path}. Run the upstream "
            "family_heldout_baselines_compare pipeline first.")
    long = pd.read_csv(long_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in PLOT_METRICS:
        plot_metric(long, metric, label, out_dir)
    print(f"[DONE] charts in {out_dir}")


if __name__ == "__main__":
    main()
