"""Figure saving helpers."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt


def save_figure_with_pdf(
    fig,
    output_path: str | os.PathLike,
    dpi: int = 300,
    facecolor: str = "white",
    pad_inches: float = 0.02,
) -> None:
    """Save a Matplotlib figure as the requested file and a same-name PDF."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor=facecolor)
    print(f"Saved: {output_path}")

    if output_path.suffix.lower() != ".pdf":
        pdf_output_path = output_path.with_suffix(".pdf")
        fig.savefig(pdf_output_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor=facecolor)
        print(f"Saved: {pdf_output_path}")


def save_plot_with_pdf(
    output_path: str | os.PathLike,
    fig=None,
    dpi: int = 300,
    facecolor: str = "white",
    pad_inches: float = 0.02,
) -> None:
    """Save the current Matplotlib plot or a provided figure with a PDF copy."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_target = fig.savefig if fig is not None else plt.savefig
    save_target(output_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor=facecolor)
    print(f"[PLOT] Saved to {output_path}")

    if output_path.suffix.lower() != ".pdf":
        pdf_output_path = output_path.with_suffix(".pdf")
        save_target(pdf_output_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor=facecolor)
        print(f"[PLOT] Saved to {pdf_output_path}")
