"""Publication figure sizing helpers."""

from __future__ import annotations

CM_TO_INCH = 1 / 2.54
DEFAULT_FIGURE_SCALE = 0.80


def cm_to_inches(length_cm: float) -> float:
    """Convert centimeters to inches."""
    return length_cm * CM_TO_INCH


def figure_size_from_cm(
    width_cm: float,
    height_cm: float,
    scale: float = DEFAULT_FIGURE_SCALE,
) -> tuple[float, float]:
    """Return a scaled Matplotlib figure size in inches."""
    return cm_to_inches(width_cm) * scale, cm_to_inches(height_cm) * scale


def figure_size_from_cm_raw(width_cm: float, height_cm: float) -> tuple[float, float]:
    """Return an unscaled Matplotlib figure size in inches."""
    return cm_to_inches(width_cm), cm_to_inches(height_cm)
