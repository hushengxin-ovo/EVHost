#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


Plot ablation study results for BioMLP-only, Embedding-only, and Fusion models.

Outputs:
  - ablation_all_future_f1_auc.png/.pdf
  - ablation_sars_class_recall.png/.pdf
  - ablation_results_long.csv
  - ablation_fairness_check.csv
Figures generated:
  - ablation_all_future_f1_auc.png/.pdf
  - ablation_sars_class_recall.png/.pdf
"""

import os
import sys

# ================= Open-source path configuration =================
# Defaults are relative to the repository root. Set EVHOST_DATA_ROOT,
# EVHOST_OUTPUT_ROOT, or EVHOST_MODEL_ROOT to use another location.
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", "./data"),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", "./outputs"),
    "model_root": os.environ.get("EVHOST_MODEL_ROOT", "./models"),
}

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Workflow overview:
# 1. Load prediction tables from the fusion and ablation models.
# 2. Align sequence IDs before computing comparable metrics.
# 3. Generate ablation summary tables and publication figures.


from functools import reduce

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from evhost import common_subset
from evhost.plotting import (
    figure_size_from_cm,
    save_figure_with_pdf,
    setup_publication_style,
    get_style_constants,
    ABLATION_COLORS,
    ERROR_CATEGORY_COLORS,
    style_axis,
    annotate_bars,
)


OUTPUT_DIR = (
    os.path.join(CONFIG["data_root"], "external/ablation_plots")
)
BASE_DIR = (
    os.path.join(CONFIG["data_root"], "external/ablation")
)
# Evaluation thresholds and model display mappings used in comparison figures.
THRESHOLD = 0.5

MODELS = ["BioMLP Only", "Embedding Only", "BioMLP + Embedding"]
PLOT_DATASETS = ["All Future", "SARS-CoV-2"]
METRICS = ["F1", "AUC"]

DATASET_DISPLAY_MAPPING = {
    "All Future": "All Future",
    "SARS-CoV-2": "SARS-CoV-2 related viruses",
}

AUC_DISPLAY_NAMES = {
    "BioMLP Only": "BioMLP Only",
    "Embedding Only": "Embedding Only",
    "BioMLP + Embedding": "BioMLP+Embedding",
}

# Setup publication style and get style constants
setup_publication_style(base_font_size=6)
style_constants = get_style_constants()

# Extract commonly used constants
FACECOLOR = style_constants['FACECOLOR']
AX_FACE = style_constants['AX_FACE']
TEXT_COLOR = style_constants['TEXT_COLOR']
LABEL_COLOR = style_constants['LABEL_COLOR']
AXIS_LABEL_SIZE = style_constants['AXIS_LABEL_SIZE']
TITLE_FONT_SIZE = style_constants['TITLE_FONT_SIZE']
LEGEND_FONT_SIZE = style_constants['LEGEND_FONT_SIZE']
ANNOTATION_FONT_SIZE = style_constants['ANNOTATION_FONT_SIZE']
BAR_WIDTH = style_constants['BAR_WIDTH']

# Use shared color schemes
COLORS = ABLATION_COLORS

EXCEL_PATH = os.environ.get(
    "EVHOST_ALL_FUTURE_EXCEL",
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/all_future_data_compare.xlsx"),
)
PU_RESULTS_PATH = os.environ.get(
    "EVHOST_ALL_FUTURE_PU_RESULTS",
    os.path.join(CONFIG["output_root"],
                 "results_future_pu_meanpool_fusion_biomlp/all_future_predictions.csv"),
)
BINARY_RESULTS_PATH = os.path.join(
    CONFIG["output_root"],
    "results_future_binary_fusion_unified_biomlp/all_future_predictions.csv",
)

_COMMON_REFERENCE_CACHE = None


def common_reference_ids():
    """Accessions of the common comparable subset (every compared model scored).

    The ablation comparison is only fair when all compared models are scored on
    the same sequences; restricting to this subset also keeps the ablation
    numbers consistent with the main model comparison.
    """
    global _COMMON_REFERENCE_CACHE
    if _COMMON_REFERENCE_CACHE is not None:
        return _COMMON_REFERENCE_CACHE

    ids = set()
    try:
        excel = pd.read_excel(EXCEL_PATH, sheet_name=0)
        our = pd.read_csv(PU_RESULTS_PATH)
        binary = pd.read_csv(BINARY_RESULTS_PATH) if os.path.exists(BINARY_RESULTS_PATH) else None
        frame = common_subset.build_common_subset(
            our_df=our, excel_df=excel, binary_df=binary, id_column="ID")
        keep = common_subset.common_mask(frame)
        ids = {str(v).split(".")[0] for v in frame.loc[keep, "virus_ID"]}
        print(f"[REFERENCE] common comparable subset: {len(ids)} sequences")
    except Exception as exc:
        print(f"[WARNING] common reference unavailable ({exc}); "
              f"falling back to the ablation intersection only")

    _COMMON_REFERENCE_CACHE = ids
    return ids


SARBECOVIRUS_TEST_SET_PATH = os.environ.get(
    "EVHOST_SARBECO_TEST_SET",
    os.path.join(CONFIG["output_root"],
                 "sarbecovirus_positive_clear_negative_comparison",
                 "sarbecovirus_positive_clear_negative_test_set.csv"),
)

_SARBECO_REFERENCE_CACHE = None


def sarbecovirus_reference_ids():
    """Accessions of the clear-negative sarbecovirus evaluation set.

    Generated by ``compare_sarbecovirus_positive_clear_negative_models.py``:
    95 sarbecovirus positives paired with 100 clear-negative sequences.
    """
    global _SARBECO_REFERENCE_CACHE
    if _SARBECO_REFERENCE_CACHE is not None:
        return _SARBECO_REFERENCE_CACHE

    ids = set()
    try:
        test_df = pd.read_csv(SARBECOVIRUS_TEST_SET_PATH)
        id_col = next((c for c in ("virus_ID", "ID", "refseq.id", "Accession", "accession")
                       if c in test_df.columns), test_df.columns[0])
        ids = {str(v).split(".")[0] for v in test_df[id_col]}
        print(f"[REFERENCE] sarbecovirus clear-negative set: {len(ids)} sequences")
    except Exception as exc:
        print(f"[WARNING] sarbecovirus reference unavailable ({exc}); "
              f"using the sarbecovirus prediction table as-is")

    _SARBECO_REFERENCE_CACHE = ids
    return ids


PREDICTION_FILES = {
    "BioMLP Only": {
        "All Future": os.path.join(BASE_DIR, "results_biomlp_only_future", "future_predictions.csv"),
        "SARS-CoV-2": os.path.join(BASE_DIR, "results_biomlp_only_future", "sars_predictions.csv"),
        "Influenza": os.path.join(BASE_DIR, "results_biomlp_only_future", "flu_predictions.csv"),
    },
    "BioMLP + Embedding": {
        "All Future": os.path.join(BASE_DIR, "results_future_pu_meanpool_fusion_biomlp", "all_future_predictions.csv"),
        "SARS-CoV-2": os.path.join(BASE_DIR, "results_future_pu_meanpool_fusion_biomlp", "sars_cov_2_predictions.csv"),
        "Influenza": os.path.join(BASE_DIR, "results_future_pu_meanpool_fusion_biomlp", "influenza_predictions.csv"),
    },
}
EMBEDDING_PREDICTIONS = os.path.join(
    BASE_DIR,
    "results_embedding_only",
    "future_evaluation",
    "all_future_predictions.csv",
)


# Format percentage label step used by this workflow.
def format_percentage_label(value):
    if np.isnan(value):
        return ""
    return f"{value:.1%}"


# Normalize id step used by this workflow.
def normalize_id(value):
    return str(value).strip().split(".", 1)[0]


# Standardize prediction frame step used by this workflow.
def standardize_prediction_frame(df, model, dataset):
    required = {"ID", "true_label", "prob_human"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{model} {dataset} missing columns: {sorted(missing)}")

    out = df[["ID", "true_label", "prob_human"]].copy()
    out["Model"] = model
    out["Dataset"] = dataset
    out["ID_norm"] = out["ID"].map(normalize_id)
    out = out.dropna(subset=["ID_norm", "true_label", "prob_human"])
    out["true_label"] = out["true_label"].astype(int)
    out["prob_human"] = out["prob_human"].astype(float)
    return out.drop_duplicates(subset=["ID_norm"], keep="first")


# Load embedding predictions step used by this workflow.
def load_embedding_predictions(dataset):
    if not os.path.exists(EMBEDDING_PREDICTIONS):
        raise FileNotFoundError(f"Missing embedding-only predictions: {EMBEDDING_PREDICTIONS}")

    df = pd.read_csv(EMBEDDING_PREDICTIONS)
    if dataset != "All Future" and "Source" not in df.columns:
        raise ValueError(f"Embedding-only predictions missing Source column: {EMBEDDING_PREDICTIONS}")

    if dataset == "SARS-CoV-2":
        df = df[df["Source"] == "SARS-CoV-2"].copy()
    elif dataset == "Influenza":
        df = df[df["Source"] == "Influenza"].copy()
    elif dataset != "All Future":
        raise ValueError(f"Unsupported dataset: {dataset}")

    return standardize_prediction_frame(df, "Embedding Only", dataset)


# Load prediction frame step used by this workflow.
def load_prediction_frame(model, dataset):
    if model == "Embedding Only":
        source = "All Future" if dataset == "SARS-CoV-2" else dataset
        frame = load_embedding_predictions(source)
        if dataset != source:
            frame = frame.copy()
            frame["Dataset"] = dataset
        return frame

    source_dataset = "All Future" if dataset == "SARS-CoV-2" else dataset
    path = PREDICTION_FILES[model][source_dataset]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {model} {source_dataset} predictions: {path}")

    frame = pd.read_csv(path)
    if source_dataset == "All Future" and model == "BioMLP Only":
        # The BioMLP-only run writes the SARS-CoV-2-related and influenza subsets
        # to separate files, so the combined future dataset is their union. The
        # combined files of the other two models already contain every record.
        extras = []
        for extra_name in ("sars_predictions.csv", "flu_predictions.csv"):
            extra_path = os.path.join(os.path.dirname(path), extra_name)
            if os.path.exists(extra_path):
                extras.append(pd.read_csv(extra_path))
        if extras:
            frame = pd.concat([frame] + extras, ignore_index=True)
            frame = frame.drop_duplicates(subset="ID", keep="first")

    frame = standardize_prediction_frame(frame, model, source_dataset)
    if dataset != source_dataset:
        frame = frame.copy()
        frame["Dataset"] = dataset
    return frame


# Align predictions by dataset step used by this workflow.
def align_predictions_by_dataset(dataset):
    frames = {model: load_prediction_frame(model, dataset) for model in MODELS}
    common_ids = set.intersection(*(set(frame["ID_norm"]) for frame in frames.values()))
    if dataset == "All Future":
        reference = common_reference_ids()
        if reference:
            common_ids = {cid for cid in common_ids if str(cid) in reference}
    elif dataset == "SARS-CoV-2":
        reference = sarbecovirus_reference_ids()
        if reference:
            common_ids = {cid for cid in common_ids if str(cid) in reference}
    if not common_ids:
        raise ValueError(f"No common IDs found for dataset: {dataset}")

    aligned = {}
    for model, frame in frames.items():
        sub = frame[frame["ID_norm"].isin(common_ids)].copy()
        aligned[model] = sub.sort_values("ID_norm").reset_index(drop=True)

    label_tables = [
        frame[["ID_norm", "true_label"]].rename(columns={"true_label": model})
        for model, frame in aligned.items()
    ]
    labels = reduce(lambda left, right: left.merge(right, on="ID_norm"), label_tables)
    model_label_cols = [col for col in labels.columns if col != "ID_norm"]
    consistent_mask = labels[model_label_cols].nunique(axis=1) == 1
    consistent_ids = set(labels.loc[consistent_mask, "ID_norm"])
    label_mismatches = int((~consistent_mask).sum())

    for model, frame in aligned.items():
        aligned[model] = (
            frame[frame["ID_norm"].isin(consistent_ids)]
            .sort_values("ID_norm")
            .reset_index(drop=True)
        )

    fairness_row = {
        "Dataset": dataset,
        "Threshold": THRESHOLD,
        "Aligned_N": len(consistent_ids),
        "Label_Mismatches_Removed": label_mismatches,
    }
    for model, frame in frames.items():
        fairness_row[f"{model}_Raw_N"] = len(frame)

    return aligned, fairness_row


# Safe roc auc step used by this workflow.
def safe_roc_auc(y_true, y_score):
    return roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan


# Compute ablation metrics step used by this workflow.
def compute_ablation_metrics(y_true, y_prob):
    y_pred = (y_prob >= THRESHOLD).astype(int)
    auc = safe_roc_auc(y_true, y_prob)
    human_prob = y_prob[y_true == 1].mean() if (y_true == 1).sum() > 0 else np.nan
    nonhuman_prob = y_prob[y_true == 0].mean() if (y_true == 0).sum() > 0 else np.nan
    human_mask = y_true == 1
    unknown_mask = y_true == 0
    n_human = int(human_mask.sum())
    n_unknown = int(unknown_mask.sum())
    human_predicted_human = int((human_mask & (y_pred == 1)).sum())
    unknown_predicted_unknown = int((unknown_mask & (y_pred == 0)).sum())
    return {
        "Threshold": THRESHOLD,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": auc,
        "Gap": human_prob - nonhuman_prob,
        "Human_Prob": human_prob,
        "NonHuman_Prob": nonhuman_prob,
        "Human_Predicted_Human_Count": human_predicted_human,
        "Human_Predicted_Human_Rate": human_predicted_human / n_human if n_human else np.nan,
        "Unknown_Predicted_Unknown_Count": unknown_predicted_unknown,
        "Unknown_Predicted_Unknown_Rate": (
            unknown_predicted_unknown / n_unknown if n_unknown else np.nan
        ),
    }


# Build aligned ablation table step used by this workflow.
def build_aligned_ablation_table():
    result_rows = []
    fairness_rows = []
    aligned_by_dataset = {}

    for dataset in PLOT_DATASETS:
        aligned, fairness_row = align_predictions_by_dataset(dataset)
        aligned_by_dataset[dataset] = aligned
        fairness_rows.append(fairness_row)

    for dataset in PLOT_DATASETS:
        aligned = aligned_by_dataset[dataset]
        for model, frame in aligned.items():
            y_true = frame["true_label"].to_numpy()
            y_prob = frame["prob_human"].to_numpy()
            result_rows.append({
                "Model": model,
                "Dataset": dataset,
                "N": len(frame),
                "N_Human": int(y_true.sum()),
                "N_NonHuman": int((1 - y_true).sum()),
                "N_Unknown": int((1 - y_true).sum()),
                **compute_ablation_metrics(y_true, y_prob),
            })

    return pd.DataFrame(result_rows), pd.DataFrame(fairness_rows), aligned_by_dataset


# Build error complementarity table step used by this workflow.


# Plot all future f1 auc step used by this workflow.
def plot_all_future_f1_auc(df, out_path):




    fig, ax = plt.subplots(
        figsize=figure_size_from_cm(10.8, 7.6),
        facecolor=FACECOLOR,
    )
    width = BAR_WIDTH

    subset = df[df["Dataset"] == "All Future"]
    x = np.arange(len(METRICS))
    for i, model in enumerate(MODELS):
        row = subset[subset["Model"] == model].iloc[0]
        values = [row[metric] for metric in METRICS]
        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width=width,
            label=model,
            color=COLORS[model],
            alpha=0.90,
            edgecolor="none",
            linewidth=0.0,
            zorder=3,
        )
        annotate_bars(ax, bars)

    style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=AXIS_LABEL_SIZE, color=LABEL_COLOR)
    ax.set_title(
        DATASET_DISPLAY_MAPPING["All Future"],
        fontsize=TITLE_FONT_SIZE,
        fontweight="normal",
        color=TEXT_COLOR,
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=1.0,
        handletextpad=0.5,
        columnspacing=0.8,
    )
    fig.subplots_adjust(left=0.16, right=0.995, top=0.78, bottom=0.16)
    save_figure_with_pdf(fig, out_path, facecolor=FACECOLOR)
    plt.close(fig)


# Plot sars class recall step used by this workflow.
def plot_sars_class_recall(df, out_path):
    fig, ax = plt.subplots(
        figsize=figure_size_from_cm(11.0, 7.6),
        facecolor=FACECOLOR,
    )
    subset = df[df["Dataset"] == "SARS-CoV-2"].set_index("Model").loc[MODELS].reset_index()
    x = np.arange(len(MODELS))
    mean_width = 0.34
    unknown_values = subset["Unknown_Predicted_Unknown_Rate"].to_numpy(dtype=float)
    human_values = subset["Human_Predicted_Human_Rate"].to_numpy(dtype=float)
    bars_unknown = ax.bar(
        x - mean_width / 2,
        unknown_values,
        mean_width,
        label="Unknown",
        color="#0072B2",
        alpha=0.88,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
    )
    bars_human = ax.bar(
        x + mean_width / 2,
        human_values,
        mean_width,
        label="Human",
        color="#E69F00",
        alpha=0.88,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
    )
    value_label_offset = 0.025
    for bars in (bars_unknown, bars_human):
        for bar in bars:
            height = bar.get_height()
            if np.isnan(height):
                continue
            is_tiny = 0 < abs(height) < 0.001
            label_y = 0.030 if is_tiny else min(height + value_label_offset, 0.985)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                format_percentage_label(height),
                ha="center",
                va="bottom",
                fontsize=ANNOTATION_FONT_SIZE,
                rotation=0,
                color=TEXT_COLOR,
            )

    style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, rotation=18, ha="right")
    ax.tick_params(axis="x", pad=0)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel("Class-wise recall", fontsize=AXIS_LABEL_SIZE, color=LABEL_COLOR)
    ax.set_title(
        DATASET_DISPLAY_MAPPING["SARS-CoV-2"],
        fontsize=TITLE_FONT_SIZE,
        fontweight="normal",
        color=TEXT_COLOR,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=1.0,
        handletextpad=0.5,
        columnspacing=0.8,
    )
    fig.subplots_adjust(left=0.17, right=0.995, top=0.78, bottom=0.24)
    save_figure_with_pdf(fig, out_path, facecolor=FACECOLOR)
    plt.close(fig)


# Plot error complementarity step used by this workflow.


# Run the script workflow from data loading through output generation.
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, fairness_df, aligned_by_dataset = build_aligned_ablation_table()

    csv_path = os.path.join(OUTPUT_DIR, "ablation_results_long.csv")
    fairness_path = os.path.join(OUTPUT_DIR, "ablation_fairness_check.csv")
    all_future_plot_path = os.path.join(OUTPUT_DIR, "ablation_all_future_f1_auc.png")
    sars_plot_path = os.path.join(OUTPUT_DIR, "ablation_sars_class_recall.png")

    df.to_csv(csv_path, index=False)
    fairness_df.to_csv(fairness_path, index=False)
    plot_all_future_f1_auc(df, all_future_plot_path)
    plot_sars_class_recall(df, sars_plot_path)

    print("=" * 68)
    print(f"Ablation plots generated with aligned IDs and threshold={THRESHOLD}")
    print("=" * 68)
    print(f"Saved table: {csv_path}")
    print(f"Saved fairness check: {fairness_path}")
    print(f"Saved All Future figure: {all_future_plot_path} and {os.path.splitext(all_future_plot_path)[0]}.pdf")
    print(f"Saved SARS figure: {sars_plot_path} and {os.path.splitext(sars_plot_path)[0]}.pdf")
    print("\nFairness summary:")
    print(fairness_df.to_string(index=False))


if __name__ == "__main__":
    main()


