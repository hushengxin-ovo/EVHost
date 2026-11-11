# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Family-level heldout evaluation for the MeanPool Fusion nnPU model.

This script reuses:
  - training: external scripts supplied via EVHOST_*predict_human_pu_meanpool_fusion_biomlp.py
  - prediction utilities: external scripts supplied via EVHOST_*predict_future_pu_meanpool_fusion_biomlp.py

For each heldout family, it:
  1. creates a filtered metadata table with that family removed,
  2. monkey-patches the training module to use the filtered metadata and a family-specific output dir,
  3. retrains the model,
  4. loads the heldout model and evaluates only future (>2016 by default) records from that family,
  5. writes per-family predictions and a summary CSV.

Use --analyze-only first to rank candidate families without running training.
"""

import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_SCRIPT_DIR = EXTERNAL_ROOT / "external" / "script"
DEFAULT_TRAIN_SCRIPT = EXTERNAL_SCRIPT_DIR / "predict_human_pu_meanpool_fusion_biomlp.py"
DEFAULT_PREDICT_SCRIPT = EXTERNAL_SCRIPT_DIR / "predict_future_pu_meanpool_fusion_biomlp.py"

EXTERNAL_ROOT = Path(os.environ.get("EVHOST_EXTERNAL_ROOT", "downstream_tasks"))
DATA_PATH = EXTERNAL_ROOT / "external" / "BERT-infect_dataset" / "000_supplementary_table_2.txt"
EMBEDDING_DIR = EXTERNAL_ROOT / "external" / "virus_embedding"
FEATURE_CACHE_DIR = EXTERNAL_ROOT / "external" / "features_cache"
BASE_OUTPUT_DIR = EXTERNAL_ROOT / "evaluate_model" / "family_heldout_meanpool_fusion"

# Paper terminology: the model-selection window (2015-2017) is the union of the
# `val` mask (2015-2016, validation loss and checkpoint selection) and the
# `test` mask (2017 records, monitored only). The paper's post-2018 prediction
# benchmark is evaluated by the separate prediction scripts.
TRAIN_YEAR_END = 2014
VAL_YEAR_START = 2015
VAL_YEAR_END = 2016
DEFAULT_HELDOUT_YEAR_START = 2018
DEFAULT_FAMILIES = [
    "Flaviviridae",
    "Phenuiviridae",
    "Picornaviridae",
    "Reoviridae",
    "Paramyxoviridae",
    "Arenaviridae",
    "Nairoviridae",
    "Caliciviridae",
]
EXCLUDED_HELDOUT_FAMILIES = {"Coronaviridae", "Togaviridae"}

CM_TO_INCH = 1 / 2.54
FIGURE_SCALE = 0.80
FONT_PRIMARY = "Arial"
FONT_FALLBACKS = [FONT_PRIMARY]
PLOT_FONT_SIZE = 7
AXIS_LINEWIDTH = 0.5
MAJOR_TICK_WIDTH = 0.5
MAJOR_TICK_LENGTH = 2.0
GRID_LINEWIDTH = 0.5
GRID_ALPHA = 0.22
SAVE_PAD_INCH = 0.02
FIGURE_DPI = 300
TEXT_COLOR = "black"
HELDOUT_BAR_COLOR = "#009E73"

plt.style.use("default")
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": FONT_PRIMARY,
    "font.sans-serif": FONT_FALLBACKS,
    "font.size": PLOT_FONT_SIZE,
    "axes.labelsize": PLOT_FONT_SIZE,
    "axes.titlesize": PLOT_FONT_SIZE,
    "xtick.labelsize": PLOT_FONT_SIZE,
    "ytick.labelsize": PLOT_FONT_SIZE,
    "legend.fontsize": PLOT_FONT_SIZE,
    "axes.linewidth": AXIS_LINEWIDTH,
    "xtick.major.width": MAJOR_TICK_WIDTH,
    "ytick.major.width": MAJOR_TICK_WIDTH,
    "xtick.major.size": MAJOR_TICK_LENGTH,
    "ytick.major.size": MAJOR_TICK_LENGTH,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": SAVE_PAD_INCH,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "legend.labelcolor": TEXT_COLOR,
})


def import_module_from_path(module_name, path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {module_name} script: {path}\n"
            "Pass the correct path with --train-script or --predict-script."
        )
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def resolve_script_path(explicit_path, script_name):
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    candidates = [
        EXTERNAL_SCRIPT_DIR / script_name,
        EXTERNAL_ROOT / "external" / script_name,
        REPO_ROOT / "downstream_tasks" / "external" / script_name,
        REPO_ROOT / "downstream_tasks" / "external" / "script" / script_name,
        Path.cwd() / "downstream_tasks" / "external" / script_name,
        Path.cwd() / "downstream_tasks" / "external" / "script" / script_name,
        Path.cwd() / "external" / script_name,
        Path.cwd() / "external" / "script" / script_name,
        Path(__file__).resolve().parent / script_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def safe_name(text):
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return text.strip("_") or "unknown"


def read_metadata_with_preamble(path):
    with open(path, "r", encoding="latin-1") as handle:
        lines = handle.readlines()
    preamble = lines[:4]
    df = pd.read_csv(path, sep="\t", skiprows=4, encoding="latin-1", low_memory=False)
    return preamble, df


def write_metadata_with_preamble(df, preamble, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="latin-1", newline="") as handle:
        handle.writelines(preamble)
        df.to_csv(handle, sep="\t", index=False)


def extract_year(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "unknown", "-"}:
        return np.nan
    for separator in ["-", "/"]:
        if separator in text:
            text = text.split(separator)[0]
            break
    try:
        year = int(float(text))
    except ValueError:
        return np.nan
    return year if 1900 <= year <= 2100 else np.nan


def normalize_metadata(df):
    df = df.copy()
    if "Family" not in df.columns:
        raise ValueError("Metadata must contain a Family column.")
    if "Host" not in df.columns:
        raise ValueError("Metadata must contain a Host column.")

    df["Family"] = df["Family"].astype(str).str.strip()
    df["Host"] = df["Host"].astype(str).str.strip()
    df["label"] = df["Host"].str.lower().str.contains("human|homo sapiens", regex=True).astype(int)

    if "collection_year" in df.columns:
        df["year"] = pd.to_numeric(df["collection_year"], errors="coerce")
    elif "Collection_Date" in df.columns:
        df["year"] = df["Collection_Date"].apply(extract_year)
    else:
        raise ValueError("Metadata must contain collection_year or Collection_Date.")

    if "dataset" in df.columns:
        df["dataset"] = df["dataset"].astype(str).str.lower().str.strip()
    else:
        df["dataset"] = "unknown"
    return df


def add_temporal_split(df):
    df = df.copy()
    df["temporal_split"] = "Unassigned"
    df.loc[df["year"].le(TRAIN_YEAR_END), "temporal_split"] = f"Train <={TRAIN_YEAR_END}"
    df.loc[
        df["year"].ge(VAL_YEAR_START) & df["year"].le(VAL_YEAR_END),
        "temporal_split",
    ] = f"Val {VAL_YEAR_START}-{VAL_YEAR_END}"
    df.loc[df["year"].gt(VAL_YEAR_END), "temporal_split"] = f"Test >{VAL_YEAR_END}"
    return df


def summarize_family_candidates(df):
    rows = []
    for family, fam_df in df.groupby("Family"):
        splits = add_temporal_split(fam_df)
        row = {"family": family}
        for split in [f"Train <={TRAIN_YEAR_END}", f"Val {VAL_YEAR_START}-{VAL_YEAR_END}", f"Test >{VAL_YEAR_END}"]:
            part = splits[splits["temporal_split"] == split]
            key = split.split()[0].lower()
            row[f"{key}_total"] = len(part)
            row[f"{key}_human"] = int(part["label"].sum())
            row[f"{key}_unlabeled"] = int((part["label"] == 0).sum())
        test_total = row[f"test_total"]
        test_human = row[f"test_human"]
        test_unlabeled = row[f"test_unlabeled"]
        row["test_has_both_labels"] = test_human > 0 and test_unlabeled > 0
        row["recommended"] = (
            row["train_total"] >= 300
            and row["val_total"] >= 100
            and test_total >= 100
            and test_human >= 20
            and test_unlabeled >= 20
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["recommended", "test_has_both_labels", "test_total", "val_total", "train_total"],
        ascending=[False, False, False, False, False],
    )


def create_filtered_metadata(original_df, preamble, heldout_family, output_dir):
    filtered = original_df[original_df["Family"].astype(str).str.strip() != heldout_family].copy()
    filtered_path = output_dir / f"metadata_without_{safe_name(heldout_family)}.txt"
    write_metadata_with_preamble(filtered, preamble, filtered_path)
    return filtered_path, filtered


def load_model_from_checkpoint(predict_mod, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = predict_mod.FusionClassifier(
        d_evo=checkpoint.get("d_evo", predict_mod.HIDDEN_DIM),
        k_bio=checkpoint.get("k_bio", predict_mod.CPB_COMPRESSED_DIM + predict_mod.NON_CPB_DIM),
        d_bio=checkpoint.get("d_bio", predict_mod.D_BIO),
        evo_reduced_dim=checkpoint.get("evo_reduced_dim", predict_mod.EVO_REDUCED_DIM),
        evo_dropout=predict_mod.EVO_DROPOUT,
        head_dropout=predict_mod.HEAD_DROPOUT,
        bio_dropout=predict_mod.BIO_DROPOUT,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def filter_data_by_ids(data, keep_ids):
    keep_ids = set(str(x) for x in keep_ids)
    mask = np.array([str(seq_id) in keep_ids or str(seq_id).split(".")[0] in keep_ids for seq_id in data["ids"]])
    if not mask.any():
        return None
    return {
        "embeddings": data["embeddings"][mask],
        "cpb_feats": data["cpb_feats"][mask],
        "non_cpb_feats": data["non_cpb_feats"][mask],
        "labels": data["labels"][mask],
        "ids": [seq_id for seq_id, keep in zip(data["ids"], mask) if keep],
        "hosts": [host for host, keep in zip(data["hosts"], mask) if keep],
    }


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "n": len(y_true),
        "human": int(np.sum(y_true == 1)),
        "unlabeled": int(np.sum(y_true == 0)),
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mean_prob_human": float(np.mean(y_prob[y_true == 1])) if np.any(y_true == 1) else np.nan,
        "mean_prob_unlabeled": float(np.mean(y_prob[y_true == 0])) if np.any(y_true == 0) else np.nan,
        "predicted_positive": int(np.sum(y_pred == 1)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
        metrics["auprc"] = average_precision_score(y_true, y_prob)
    else:
        metrics["auc"] = np.nan
        metrics["auprc"] = np.nan
    metrics["prob_gap"] = metrics["mean_prob_human"] - metrics["mean_prob_unlabeled"]
    return metrics


def figure_size_from_cm(width_cm, height_cm):
    return width_cm * CM_TO_INCH * FIGURE_SCALE, height_cm * CM_TO_INCH * FIGURE_SCALE


def choose_bar_figure_width_cm(num_items, max_label_chars=0):
    width_cm = 5.8 if num_items <= 5 else 7.4
    if max_label_chars >= 12:
        width_cm = max(width_cm, 8.0)
    if num_items >= 8 or max_label_chars >= 18:
        width_cm = max(width_cm, 9.5)
    return max(5.0, min(width_cm, 9.5))


def categorical_axis_layout(labels):
    labels = [str(label) for label in labels]
    max_label_chars = max((len(label) for label in labels), default=0)
    rotate = len(labels) >= 5 or max_label_chars >= 11
    return {
        "width_cm": choose_bar_figure_width_cm(len(labels), max_label_chars),
        "rotation": 45 if rotate else 0,
        "ha": "right" if rotate else "center",
        "bottom": 0.28 if rotate else 0.16,
    }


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


def save_figure_with_pdf(fig, output_path):
    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        pad_inches=SAVE_PAD_INCH,
        facecolor="white",
    )
    print(f"[SAVE] {output_path}")
    output_root, output_ext = os.path.splitext(str(output_path))
    if output_ext.lower() != ".pdf":
        pdf_path = f"{output_root}.pdf"
        fig.savefig(
            pdf_path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
            pad_inches=SAVE_PAD_INCH,
            facecolor="white",
        )
        print(f"[SAVE] {pdf_path}")


def evaluate_heldout_family(
    predict_mod,
    model_dir,
    family,
    original_df,
    output_dir,
    threshold=None,
    heldout_year_start=DEFAULT_HELDOUT_YEAR_START,
):
    device = torch.device(predict_mod.DEVICE)
    public_checkpoint_path = model_dir / "evhost_best.pt"
    legacy_checkpoint_path = model_dir / "fusion_classifier_val_best.pt"
    if public_checkpoint_path.exists():
        checkpoint_path = public_checkpoint_path
    elif legacy_checkpoint_path.exists():
        checkpoint_path = legacy_checkpoint_path
    else:
        raise FileNotFoundError(
            "Missing heldout checkpoint. "
            f"Checked public path {public_checkpoint_path} and legacy fallback {legacy_checkpoint_path}"
        )
    print(f"[MODEL] Using heldout checkpoint: {checkpoint_path}")

    model, checkpoint = load_model_from_checkpoint(predict_mod, checkpoint_path, device)
    threshold = threshold if threshold is not None else float(checkpoint.get("optimal_threshold", 0.5))

    cpb_mean = checkpoint.get("cpb_mean", np.zeros(predict_mod.CPB_DIM))
    cpb_std = checkpoint.get("cpb_std", np.ones(predict_mod.CPB_DIM))
    non_cpb_mean = checkpoint.get("non_cpb_mean", np.zeros(predict_mod.NON_CPB_DIM))
    non_cpb_std = checkpoint.get("non_cpb_std", np.ones(predict_mod.NON_CPB_DIM))

    meta_sources = [(str(DATA_PATH), None, "Host", None)]
    future_feature_path = str(FEATURE_CACHE_DIR / "future_features_with_ids.pkl")
    future_data = predict_mod.load_future_dataset(
        str(EMBEDDING_DIR / "all_future_embeddings.npz"),
        meta_sources,
        future_feature_path,
        cpb_mean,
        cpb_std,
        non_cpb_mean,
        non_cpb_std,
        f"Heldout {family}",
    )
    if future_data is None:
        raise RuntimeError("Could not load future data for heldout evaluation.")

    id_col = original_df.columns[0]
    future_family = original_df[
        (original_df["Family"].astype(str).str.strip() == family)
        & (original_df["year"].ge(heldout_year_start))
    ].copy()
    keep_ids = set(future_family[id_col].astype(str))
    keep_ids.update(seq_id.split(".")[0] for seq_id in keep_ids)
    heldout_data = filter_data_by_ids(future_data, keep_ids)
    if heldout_data is None:
        raise RuntimeError(f"No future embeddings matched heldout family: {family}")

    probs = predict_mod.predict_fusion(
        model,
        heldout_data["embeddings"],
        heldout_data["cpb_feats"],
        heldout_data["non_cpb_feats"],
        device,
    )
    probs = np.nan_to_num(probs, nan=0.5)
    metrics = compute_metrics(heldout_data["labels"], probs, threshold)
    metrics["family"] = family

    predictions = pd.DataFrame(
        {
            "ID": heldout_data["ids"],
            "true_label": heldout_data["labels"],
            "pred": (probs >= threshold).astype(int),
            "prob_human": probs,
            "Host": heldout_data["hosts"],
            "Family": family,
        }
    )
    pred_path = output_dir / f"heldout_{safe_name(family)}_future_predictions.csv"
    predictions.to_csv(pred_path, index=False)
    print(f"[SAVE] {pred_path}")
    return metrics


def run_one_family(args, family, preamble, original_df, train_mod, predict_mod):
    family_slug = safe_name(family)
    run_dir = Path(args.output_dir) / family_slug
    train_output_dir = run_dir / "model"
    run_dir.mkdir(parents=True, exist_ok=True)

    filtered_path, filtered = create_filtered_metadata(original_df, preamble, family, run_dir)
    print(f"\n[HELDOUT] {family}")
    print(f"  Original metadata rows: {len(original_df):,}")
    print(f"  Training metadata rows after exclusion: {len(filtered):,}")
    print(f"  Filtered metadata: {filtered_path}")

    if not args.skip_train:
        train_mod.DATA_PATH = str(filtered_path)
        train_mod.OUTPUT_DIR = str(train_output_dir)
        train_mod.SARS_COV2_META_PATH = str(DATA_PATH)  # Disable special SARS-only table during generic family holdout.
        train_mod.SARS_EMB_PATH = "__disabled_for_family_heldout__"
        train_mod.EPOCHS = args.epochs if args.epochs is not None else train_mod.EPOCHS
        train_mod.main()
    else:
        print("  [SKIP] Training skipped; expecting existing checkpoint.")

    metrics = evaluate_heldout_family(
        predict_mod,
        train_output_dir,
        family,
        original_df,
        run_dir,
        threshold=args.threshold,
        heldout_year_start=args.heldout_year_start,
    )
    metrics_path = run_dir / f"heldout_{family_slug}_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[SAVE] {metrics_path}")
    return metrics


def plot_heldout_metric_comparison(summary_df, output_dir):
    """Plot heldout-family performance metrics as separate bar charts."""
    if summary_df.empty:
        print("[WARN] Empty heldout summary; skipping plots.")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = summary_df.copy()
    df["family"] = df["family"].astype(str)
    df = df[~df["family"].isin(EXCLUDED_HELDOUT_FAMILIES)].copy()
    if df.empty:
        print("[WARN] No heldout families left after filtering excluded families; skipping metric plot.")
        return
    df = df.sort_values(["auc", "auprc", "n"], ascending=[False, False, False])

    metrics = [
        ("auc", "AUROC"),
        ("auprc", "AUPRC"),
        ("f1", "F1"),
        ("recall", "Recall"),
    ]

    labels = df["family"].astype(str).tolist()
    label_layout = categorical_axis_layout(labels)
    x = np.arange(len(labels))

    for metric, label in metrics:
        fig, ax = plt.subplots(
            figsize=figure_size_from_cm(
                label_layout["width_cm"],
                6.2 if label_layout["rotation"] else 5.9,
            )
        )
        values = pd.to_numeric(df[metric], errors="coerce")
        bars = ax.bar(
            x,
            values,
            color=HELDOUT_BAR_COLOR,
            alpha=0.90,
            edgecolor="none",
            linewidth=0.0,
            width=0.76,
        )
        style_axes(ax)
        ax.set_ylabel(label, fontsize=PLOT_FONT_SIZE, color=TEXT_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(
            labels,
            rotation=label_layout["rotation"],
            ha=label_layout["ha"],
            fontsize=PLOT_FONT_SIZE,
            color=TEXT_COLOR,
        )
        ax.set_ylim(0, 1.05)
        ax.grid(
            axis="y",
            alpha=GRID_ALPHA,
            linestyle="--",
            linewidth=GRID_LINEWIDTH,
            color=TEXT_COLOR,
        )
        for bar, value in zip(bars, values):
            if pd.notna(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.012,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=PLOT_FONT_SIZE,
                    fontweight="normal",
                    color=TEXT_COLOR,
                )

        fig.suptitle(
            f"Family-heldout future performance: {label}",
            fontsize=PLOT_FONT_SIZE,
            fontweight="normal",
            y=0.97,
            color=TEXT_COLOR,
        )
        fig.subplots_adjust(
            left=0.12,
            right=0.995,
            top=0.88,
            bottom=label_layout["bottom"],
        )

        output_path = output_dir / f"heldout_family_metric_comparison_{metric}.png"
        save_figure_with_pdf(fig, output_path)
        plt.close(fig)


def write_heldout_summary_and_plots(metrics_rows, output_dir):
    summary_path = Path(output_dir) / "heldout_family_summary.csv"
    summary_df = pd.DataFrame(metrics_rows)
    if "family" in summary_df.columns:
        summary_df = summary_df[~summary_df["family"].isin(EXCLUDED_HELDOUT_FAMILIES)].copy()
    summary_df.to_csv(summary_path, index=False)
    print(f"[SAVE] {summary_path}")
    plot_heldout_metric_comparison(summary_df, output_dir)
    return summary_df


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="*", default=None, help="Families to hold out. Defaults to recommended set.")
    parser.add_argument("--top-recommended", type=int, default=0, help="Use the top N automatically recommended families.")
    parser.add_argument("--output-dir", default=str(BASE_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--analyze-only", action="store_true", help="Only write family candidate ranking; do not train.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate existing heldout checkpoints.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only plot an existing heldout_family_summary.csv; do not train or evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs for quick pilot runs.")
    parser.add_argument("--threshold", type=float, default=None, help="Evaluation threshold. Defaults to checkpoint threshold or 0.5.")
    parser.add_argument(
        "--train-script",
        default=None,
        help="Path to predict_human_pu_meanpool_fusion_biomlp.py if it is not in external scripts.",
    )
    parser.add_argument(
        "--predict-script",
        default=None,
        help="Path to predict_future_pu_meanpool_fusion_biomlp.py if it is not in external scripts.",
    )
    parser.add_argument(
        "--heldout-year-start",
        type=int,
        default=DEFAULT_HELDOUT_YEAR_START,
        help="First year included in heldout-family future evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    preamble, original_raw = read_metadata_with_preamble(DATA_PATH)
    original_df = normalize_metadata(original_raw)
    family_summary = summarize_family_candidates(original_df)
    candidate_path = output_dir / "heldout_family_candidates.csv"
    family_summary.to_csv(candidate_path, index=False)
    print(f"[SAVE] {candidate_path}")

    if args.plot_only:
        summary_path = output_dir / "heldout_family_summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary CSV for --plot-only: {summary_path}")
        summary_df = pd.read_csv(summary_path)
        plot_heldout_metric_comparison(summary_df, output_dir)
        print("\n[DONE] Heldout comparison plots generated from existing summary.")
        return

    recommended = family_summary[family_summary["recommended"]]["family"].tolist()
    print("\nRecommended heldout families from current thresholds:")
    print(", ".join(recommended[:20]) if recommended else "(none passed thresholds)")
    print("\nPractical starter set:")
    print(", ".join(DEFAULT_FAMILIES))

    if args.analyze_only:
        print("\n[STOP] --analyze-only was set; no training/evaluation executed.")
        return

    if args.families:
        families = args.families
    elif args.top_recommended > 0:
        families = recommended[: args.top_recommended]
    else:
        families = DEFAULT_FAMILIES

    excluded_requested = [family for family in families if family in EXCLUDED_HELDOUT_FAMILIES]
    if excluded_requested:
        print(f"\n[INFO] Excluding imbalanced heldout families: {', '.join(excluded_requested)}")
        families = [family for family in families if family not in EXCLUDED_HELDOUT_FAMILIES]

    if not families:
        raise ValueError("No families selected. Pass --families or lower recommendation thresholds.")

    train_script = resolve_script_path(args.train_script, "predict_human_pu_meanpool_fusion_biomlp.py")
    predict_script = resolve_script_path(args.predict_script, "predict_future_pu_meanpool_fusion_biomlp.py")
    print(f"\n[INFO] Training script: {train_script}")
    print(f"[INFO] Prediction script: {predict_script}")

    train_mod = import_module_from_path("heldout_train_meanpool_fusion", train_script)
    predict_mod = import_module_from_path("heldout_predict_meanpool_fusion", predict_script)
    predict_mod.DATA_PATH = str(DATA_PATH)
    predict_mod.EMBEDDING_DIR = str(EMBEDDING_DIR)
    predict_mod.NEW_FEATURE_CACHE_DIR = str(FEATURE_CACHE_DIR)

    all_metrics = []
    for family in families:
        metrics = run_one_family(args, family, preamble, original_df, train_mod, predict_mod)
        all_metrics.append(metrics)
        write_heldout_summary_and_plots(all_metrics, output_dir)

    print("\n[DONE] Family heldout evaluation completed.")


if __name__ == "__main__":
    main()


