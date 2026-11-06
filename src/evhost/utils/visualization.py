"""Visualization utilities for model predictions and analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_score_distribution(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    output_path: str,
    threshold: float = 0.5,
    figsize: tuple[float, float] = (10, 6),
    dpi: int = 150,
) -> None:
    """Plot probability distribution for human vs non-human predictions."""
    plt.figure(figsize=figsize)

    human_probs = y_prob[y_true == 1]
    nonhuman_probs = y_prob[y_true == 0]
    gap = (
        human_probs.mean() - nonhuman_probs.mean()
        if len(human_probs) > 0 and len(nonhuman_probs) > 0
        else 0
    )

    plt.hist(
        nonhuman_probs,
        bins=50,
        alpha=0.6,
        label=f"Non-Human (n={len(nonhuman_probs)})",
        color="blue",
        density=True,
    )
    plt.hist(
        human_probs,
        bins=50,
        alpha=0.6,
        label=f"Human (n={len(human_probs)})",
        color="red",
        density=True,
    )
    plt.axvline(
        x=threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Threshold={threshold:.2f}",
    )

    plt.xlabel("Predicted Probability (Human)")
    plt.ylabel("Density")
    plt.title(f"{title} (Gap={gap:.4f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def print_host_table(
    ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    hosts: np.ndarray,
    threshold: float,
    top_n: int = 20,
) -> pd.DataFrame:
    """Print and return host-level prediction statistics."""
    df = pd.DataFrame({
        "ID": ids,
        "true_label": y_true,
        "prob_human": y_prob,
        "Host": hosts,
    })
    df["pred"] = (df["prob_human"] >= threshold).astype(int)

    host_stats = (
        df.groupby("Host")
        .agg({
            "ID": "count",
            "true_label": "sum",
            "pred": "sum",
            "prob_human": "mean",
        })
        .reset_index()
    )
    host_stats.columns = ["Host", "Count", "True_Human", "Pred_Human", "Mean_Prob"]
    host_stats = host_stats.sort_values("Count", ascending=False)

    print(f"\n  {'Host':<35} {'Count':>6} {'True_H':>7} {'Pred_H':>7} {'MeanProb':>9}")
    for _, row in host_stats.head(top_n).iterrows():
        host = str(row["Host"])[:35] if pd.notna(row["Host"]) else "Unknown"
        print(
            f"  {host:<35} {int(row['Count']):>6} {int(row['True_Human']):>7} "
            f"{int(row['Pred_Human']):>7} {row['Mean_Prob']:>9.4f}"
        )

    return host_stats
