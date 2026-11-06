"""Model evaluation utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    threshold: float | None = None,
    class_names: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Compute classification evaluation metrics."""
    if class_names is None:
        class_names = ["Non-Human", "Human"]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["auc"] = roc_auc_score(y_true, y_prob)

    if verbose:
        print(f"\n{'='*50}")
        if threshold is not None:
            print(f"Threshold: {threshold:.4f}")
        for k, v in metrics.items():
            print(f"{k.capitalize()}: {v:.4f}")
        print(f"{'='*50}")
        print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
        print(confusion_matrix(y_true, y_pred))

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = "f1",
    search_range: tuple[float, float] = (0.1, 0.95),
    step: float = 0.01,
) -> tuple[float, float]:
    """Find the optimal classification threshold by maximizing a metric."""
    best_threshold = 0.5
    best_score = 0.0

    for thresh in np.arange(search_range[0], search_range[1], step):
        y_pred = (y_probs >= thresh).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "accuracy":
            score = accuracy_score(y_true, y_pred)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = thresh

    print(f"[THRESHOLD] Optimal: {best_threshold:.2f} ({metric.upper()}={best_score:.4f})")
    return best_threshold, best_score
