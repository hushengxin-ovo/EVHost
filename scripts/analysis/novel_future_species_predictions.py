# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Model predictions for species/groups present in future data but absent from past data.

This script uses only the original dataset labels and model outputs. It does
not query VHDB or apply any host-range correction.

Outputs:
  - novel_future_positive_species.csv
  - novel_future_samples_with_model_scores.csv
  - novel_future_samples_model_score_intersection.csv
  - novel_future_species_model_recognition_heatmap_summary.csv
  - novel_future_species_model_recognition_heatmap.png/.pdf
Figures generated:
  - novel_future_species_model_recognition_heatmap.png/.pdf
"""

from __future__ import annotations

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
# 1. Find future species absent from the past split.
# 2. Attach EVHost and baseline model scores to those species.
# 3. Save recall summaries and species-by-model heatmaps.


import re
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

from evhost.data import base_id, first_existing_column
from evhost.plotting import figure_size_from_cm, save_figure_with_pdf


# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
METADATA_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_2.txt")
)
EXCEL_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/all_future_data_compare.xlsx")
)
EVHOST_PREDICTION_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/all_future_predictions.csv")
)
EVHOST_SARS_PREDICTION_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/sars_cov_2_predictions.csv")
)
SARS_META_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_4.txt")
)
OUTPUT_DIR = (
    os.path.join(CONFIG["data_root"], "compare_results/false_positive_analysis/novel_future_species_model_predictions")
)
METADATA_SOURCES = [
    ("main", METADATA_PATH),
    ("sars", SARS_META_PATH),
]
EVHOST_PREDICTION_PATHS = [
    EVHOST_PREDICTION_PATH,
    EVHOST_SARS_PREDICTION_PATH,
]

# Training, splitting, and reproducibility settings.
PAST_YEAR_END = 2017
# Evaluation thresholds and model display mappings used in comparison figures.
THRESHOLD = 0.5

MODEL_COLUMNS = [
    "BioMLP_Fusion",
    "dnabert",
    "vibe",
    "deepac",
    "zoonotic_rank",
    "blast",
    "kNN",
]
MODEL_DISPLAY = {
    "BioMLP_Fusion": "EVHost",
    "dnabert": "BERT-infect DNABERT",
    "vibe": "BERT-infect VIBE",
    "deepac": "DeePac_vir",
    "zoonotic_rank": "zoonotic rank",
    "blast": "BLAST",
    "kNN": "kNN",
}
MODEL_PLOT_DISPLAY = {
    "BioMLP_Fusion": "EVHost",
    "dnabert": "BERT-infect DNABERT",
    "vibe": "BERT-infect VIBE",
    "deepac": "DeePac_vir",
    "zoonotic_rank": "zoonotic rank",
    "blast": "BLAST",
    "kNN": "kNN",
}
SUBSCRIPT_LABELS = {
    "BERT-infect DNABERT": ("BERT-infect", "DNABERT", ""),
    "BERT-infect VIBE": ("BERT-infect", "VIBE", ""),
}
SPECIES_GROUP_PATTERNS = [
    (r"hepeviridae_\d+", "Hepeviridae subtype"),
    (r"anellovirus cy[a-z]/\d{4}", "Anellovirus CY subtype"),
    (r"torque teno virus (?:\d+|az\d+_\d+)", "Torque teno virus subtype"),
    (r"torque teno midi virus \d+", "Torque teno midi virus subtype"),
    (r"torque teno mini virus \d+", "Torque teno mini virus subtype"),
    (r"betatorquevirus homini\d+", "Betatorquevirus homini subtype"),
    (r"gammatorquevirus homidi\d+", "Gammatorquevirus homidi subtype"),
    (r"gammapapillomavirus \d+", "Gammapapillomavirus subtype"),
    (r"alphapapillomavirus \d+", "Alphapapillomavirus subtype"),
    (r"human papillomavirus (?:type \d+|az\d+_\d+)", "Human papillomavirus subtype"),
    (r"human respiratory circovirus-like \d+", "Human respiratory circovirus-like subtype"),
]

# Publication figure style settings.
FIGURE_DPI = 300
FONT_PRIMARY = "Arial"
FONT_FALLBACKS = [FONT_PRIMARY]
TEXT_COLOR = "black"
BAR_BLUE = "#0072B2"
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "correct_prediction_rate",
    ["#ffffff", "#edf4fb", "#cfe2f3", "#86b8dc", "#2471a3"],
)
PREDICTION_PROBABILITY_CMAP = LinearSegmentedColormap.from_list(
    "prediction_probability",
    ["#cfd8df", "#a9c6dc", "#6faad0", "#2b7fb8", "#083f75"],
)
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": FONT_PRIMARY,
        "font.sans-serif": FONT_FALLBACKS,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": FIGURE_DPI,
        "savefig.dpi": FIGURE_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "legend.labelcolor": TEXT_COLOR,
    }
)


# Ensure dir step used by this workflow.
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# Split subscript label step used by this workflow.
def split_subscript_label(label: object):
    if not isinstance(label, str):
        return None
    for full_label, parts in SUBSCRIPT_LABELS.items():
        if label == full_label:
            return parts
        if label.startswith(full_label):
            return parts[0], parts[1], label[len(full_label):]
    return None


# Measure text in points step used by this workflow.
def measure_text_in_points(renderer, fig, text, font_prop):
    width_px, height_px, descent_px = renderer.get_text_width_height_descent(
        text,
        font_prop,
        ismath=False,
    )
    px_to_points = 72.0 / fig.dpi
    width = width_px * px_to_points
    descent = descent_px * px_to_points
    ascent = (height_px - descent_px) * px_to_points
    return width, ascent, descent


# Draw editable subscript text step used by this workflow.
def draw_editable_subscript_text(
    ax,
    x,
    y,
    label,
    *,
    transform,
    fontsize=6,
    color=TEXT_COLOR,
    fontweight="normal",
    ha="center",
    va="center",
    rotation=0,
    clip_on=False,
    subscript_scale=0.70,
    subscript_drop_scale=0.30,
    tail_gap_scale=0.18,
):
    parts = split_subscript_label(label)
    if parts is None:
        return [
            ax.text(
                x,
                y,
                label,
                transform=transform,
                fontsize=fontsize,
                color=color,
                fontweight=fontweight,
                ha=ha,
                va=va,
                rotation=rotation,
                clip_on=clip_on,
                fontfamily=FONT_PRIMARY,
            )
        ]

    main_text, sub_text, tail_text = parts
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    main_fp = FontProperties(family=FONT_FALLBACKS, size=fontsize, weight=fontweight)
    sub_size = fontsize * subscript_scale
    sub_fp = FontProperties(family=FONT_FALLBACKS, size=sub_size, weight=fontweight)
    tail_fp = FontProperties(family=FONT_FALLBACKS, size=fontsize, weight=fontweight)

    main_w, main_ascent, main_descent = measure_text_in_points(renderer, fig, main_text, main_fp)
    sub_w, sub_ascent, sub_descent = measure_text_in_points(renderer, fig, sub_text, sub_fp)
    space_w, _, _ = measure_text_in_points(renderer, fig, " ", main_fp)
    tail_w, tail_ascent, tail_descent = measure_text_in_points(renderer, fig, tail_text, tail_fp)

    sub_x = main_w + space_w
    sub_y = -fontsize * subscript_drop_scale
    tail_x = max(main_w, sub_x + sub_w) + (fontsize * tail_gap_scale if tail_text else 0.0)

    boxes = [
        (0.0, main_w, -main_descent, main_ascent),
        (sub_x, sub_x + sub_w, sub_y - sub_descent, sub_y + sub_ascent),
    ]
    if tail_text:
        boxes.append((tail_x, tail_x + tail_w, -tail_descent, tail_ascent))

    x_min = min(box[0] for box in boxes)
    x_max = max(box[1] for box in boxes)
    y_min = min(box[2] for box in boxes)
    y_max = max(box[3] for box in boxes)

    if ha == "center":
        anchor_x_local = (x_min + x_max) / 2.0
    elif ha == "right":
        anchor_x_local = x_max
    else:
        anchor_x_local = x_min

    if va == "top":
        anchor_y_local = y_max
    elif va == "bottom":
        anchor_y_local = y_min
    elif va in {"baseline", "center_baseline"}:
        anchor_y_local = 0.0
    else:
        anchor_y_local = (y_min + y_max) / 2.0

    artists = []
    theta = np.deg2rad(rotation)
    for text_value, baseline_x, baseline_y, size in [
        (main_text, 0.0, 0.0, fontsize),
        (sub_text, sub_x, sub_y, sub_size),
        (tail_text, tail_x, 0.0, fontsize),
    ]:
        if not text_value:
            continue
        local_x = baseline_x - anchor_x_local
        local_y = baseline_y - anchor_y_local
        offset_x = local_x * np.cos(theta) - local_y * np.sin(theta)
        offset_y = local_x * np.sin(theta) + local_y * np.cos(theta)
        text_transform = offset_copy(
            transform,
            fig=fig,
            x=offset_x,
            y=offset_y,
            units="points",
        )
        artists.append(
            ax.text(
                x,
                y,
                text_value,
                transform=text_transform,
                fontsize=size,
                color=color,
                fontweight=fontweight,
                ha="left",
                va="baseline",
                rotation=rotation,
                clip_on=clip_on,
                fontfamily=FONT_PRIMARY,
            )
        )

    return artists


# Apply editable xticklabels step used by this workflow.
def apply_editable_xticklabels(
    ax,
    labels,
    *,
    fontsize=6,
    rotation=0,
    color=TEXT_COLOR,
    y=-0.060,
    ha="right",
):
    ax.set_xticklabels([])
    for tick_x, label in zip(ax.get_xticks(), labels):
        draw_editable_subscript_text(
            ax,
            tick_x,
            y,
            label,
            transform=ax.get_xaxis_transform(),
            fontsize=fontsize,
            color=color,
            ha=ha,
            va="top",
            rotation=rotation,
            clip_on=False,
        )


# Clean species step used by this workflow.
def clean_species(value: object) -> str:
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "unknown"}:
        return ""
    return text


# Normalize species for source step used by this workflow.
def normalize_species_for_source(value: object, source_name: str) -> str:
    species = clean_species(value)
    if source_name == "sars" and species:
        return "SARS-CoV-2"
    return species


# Collapse subtype-like future-only species names for compact summaries.
def derive_species_group(value: object) -> str:
    """Collapse subtype-like future-only species names for compact summaries."""
    species = clean_species(value)
    lowered = species.lower().strip()
    if not species:
        return ""

    if species == "SARS-CoV-2":
        return "SARS-CoV-2"
    for pattern, group_name in SPECIES_GROUP_PATTERNS:
        if re.fullmatch(pattern, lowered):
            return group_name

    return species


# Infer label from host step used by this workflow.
def infer_label_from_host(value: object) -> float:
    text = str(value).strip().lower()
    if not text or text in {"nan", "none"}:
        return np.nan
    compact = text.replace("-", "").replace("_", "").replace(" ", "")
    if compact in {"nonhuman", "nothuman", "nohuman"}:
        return 0.0
    if text in {"0", "false", "negative", "neg", "no"}:
        return 0.0
    if text in {"1", "true", "positive", "pos", "yes"}:
        return 1.0
    return 1.0 if ("human" in text or "homo sapiens" in text) else 0.0


# Load one metadata table step used by this workflow.
def load_one_metadata_table(source_name: str, path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"  WARNING: Metadata file not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(
        path,
        sep="\t",
        skiprows=4,
        encoding="latin-1",
        low_memory=False,
    )
    if "Accession" in df.columns and "ID" not in df.columns:
        df = df.rename(columns={"Accession": "ID"})
    if "Species" not in df.columns:
        for alt in ["Organism_Name", "name", "species", "organism_name"]:
            if alt in df.columns:
                df["Species"] = df[alt]
                break
    if "Species" not in df.columns:
        print(f"  WARNING: Metadata does not contain a Species column: {path}")
        return pd.DataFrame()

    df["Species"] = df["Species"].map(lambda value: normalize_species_for_source(value, source_name))
    df = df[df["Species"] != ""].copy()
    df["Species_group"] = df["Species"].map(derive_species_group)
    df["metadata_source"] = source_name

    if "ID" in df.columns:
        df["ID"] = df["ID"].astype(str).str.strip()
        df["base_id"] = df["ID"].map(base_id)
    else:
        df["ID"] = ""
        df["base_id"] = ""

    label_col = first_existing_column(
        df,
        ["label", "true_label", "host_label", "Host_Label", "Hosts_Categories"],
    )
    if label_col is not None:
        df["label"] = pd.to_numeric(df[label_col], errors="coerce")
        missing_label = df["label"].isna()
        if missing_label.any():
            df.loc[missing_label, "label"] = df.loc[missing_label, label_col].map(
                infer_label_from_host
            )
    elif "Host" in df.columns:
        df["label"] = df["Host"].map(infer_label_from_host)
    else:
        df["label"] = np.nan

    if "dataset" in df.columns:
        df["dataset_split"] = df["dataset"].astype(str).str.strip().str.lower()
    elif "collection_year" in df.columns:
        year = pd.to_numeric(df["collection_year"], errors="coerce")
        df["dataset_split"] = np.where(year <= PAST_YEAR_END, "past", "future")
        df.loc[year.isna(), "dataset_split"] = ""
    elif source_name == "sars":
        df["dataset_split"] = "future"
    else:
        raise ValueError(
            f"Cannot determine past/future split for {path}: expected dataset or collection_year."
        )

    return df


# Load original metadata step used by this workflow.
def load_original_metadata() -> pd.DataFrame:
    tables = []
    for source_name, path in METADATA_SOURCES:
        table = load_one_metadata_table(source_name, path)
        if len(table) > 0:
            tables.append(table)

    if not tables:
        raise FileNotFoundError("No metadata tables could be loaded.")

    return pd.concat(tables, ignore_index=True, sort=False)


# Select novel future positive species samples step used by this workflow.
def deduplicate_samples_by_accession(df: pd.DataFrame, context: str) -> pd.DataFrame:
    """Keep one metadata row per sequence accession / base accession."""
    if len(df) == 0 or "base_id" not in df.columns:
        return df.copy()

    out = df.copy()
    key = out["base_id"].astype(str).str.strip()
    if "ID" in out.columns:
        fallback = out["ID"].astype(str).str.strip()
        key = key.mask(key.eq("") | key.str.lower().isin({"nan", "none"}), fallback)

    has_key = key.ne("") & ~key.str.lower().isin({"nan", "none"})
    keyed = out.loc[has_key].copy()
    unkeyed = out.loc[~has_key].copy()
    before = len(keyed)

    keyed["_dedup_key"] = key.loc[has_key]
    keyed = keyed.drop_duplicates(subset=["_dedup_key"], keep="first").drop(
        columns=["_dedup_key"]
    )
    removed = before - len(keyed)
    if removed > 0:
        print(f"  Deduplicated {context}: removed {removed} duplicate accession rows.")

    return pd.concat([keyed, unkeyed], axis=0).sort_index(kind="stable").reset_index(drop=True)


def select_novel_future_positive_species_samples(
    meta_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    past_df = meta_df[meta_df["dataset_split"] == "past"].copy()
    future_df = meta_df[meta_df["dataset_split"] == "future"].copy()
    future_df = deduplicate_samples_by_accession(future_df, "future metadata")
    if "Species_group" not in past_df.columns:
        past_df["Species_group"] = past_df["Species"].map(derive_species_group)
    if "Species_group" not in future_df.columns:
        future_df["Species_group"] = future_df["Species"].map(derive_species_group)
    past_species_groups = set(past_df["Species_group"].astype(str).str.strip())

    novel_future = future_df[~future_df["Species_group"].isin(past_species_groups)].copy()
    novel_future = novel_future.reset_index(drop=True)

    species_summary = (
        novel_future.groupby("Species_group", dropna=False)
        .agg(
            n_future_samples=("Species_group", "size"),
            n_label_positive=("label", lambda s: int((pd.to_numeric(s, errors="coerce") == 1).sum())),
            n_label_negative=("label", lambda s: int((pd.to_numeric(s, errors="coerce") == 0).sum())),
            n_label_missing=("label", lambda s: int(pd.to_numeric(s, errors="coerce").isna().sum())),
            n_original_species=("Species", lambda s: int(pd.Series(s).astype(str).nunique())),
            original_species=("Species", lambda s: "; ".join(sorted(pd.Series(s).astype(str).unique()))),
            absent_from_past_basis=("Species_group", lambda s: "Species_group"),
        )
        .reset_index()
        .rename(columns={"Species_group": "Species"})
        .sort_values(["n_future_samples", "Species"], ascending=[False, True])
    )

    species_summary = species_summary[species_summary["n_label_positive"] > 0].copy()
    keep_species_groups = set(species_summary["Species"].astype(str))
    novel_future = novel_future[novel_future["Species_group"].isin(keep_species_groups)].reset_index(drop=True)
    return novel_future, species_summary


# Fill by id step used by this workflow.
def fill_by_id(
    target: pd.DataFrame,
    source: pd.DataFrame,
    source_key: str,
    value_col: str,
    output_col: str,
) -> pd.Series:
    values = pd.Series(np.nan, index=target.index, dtype="float64")
    if source_key not in source.columns or value_col not in source.columns:
        return values

    lookup = (
        source[[source_key, value_col]]
        .dropna(subset=[source_key])
        .drop_duplicates(subset=[source_key], keep="first")
        .set_index(source_key)[value_col]
    )
    if source_key == "base_id":
        mapped = target["base_id"].map(lookup)
    else:
        mapped = target["ID"].map(lookup)
    values.loc[mapped.notna()] = pd.to_numeric(mapped[mapped.notna()], errors="coerce")
    values.name = output_col
    return values


# Overlay missing step used by this workflow.
def overlay_missing(base: pd.Series, addition: pd.Series) -> pd.Series:
    out = base.copy()
    missing = out.isna() & addition.notna()
    out.loc[missing] = addition.loc[missing]
    return out


# Add excel model scores step used by this workflow.
def add_excel_model_scores(novel_future: pd.DataFrame) -> pd.DataFrame:
    out = novel_future.copy()
    for col in ["dnabert", "vibe", "deepac", "zoonotic_rank", "blast", "kNN"]:
        out[col] = np.nan

    if not os.path.exists(EXCEL_PATH):
        print(f"  WARNING: Excel prediction file not found: {EXCEL_PATH}")
        return out

    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0).copy()
    id_col = "virus_ID" if "virus_ID" in excel_df.columns else excel_df.columns[0]
    excel_df[id_col] = excel_df[id_col].astype(str).str.strip()
    excel_df["base_id"] = excel_df[id_col].map(base_id)

    refseq_col = "refseq.id" if "refseq.id" in excel_df.columns else None
    if refseq_col:
        excel_df[refseq_col] = excel_df[refseq_col].astype(str).str.strip()

    for model_col in ["dnabert", "vibe", "deepac", "zoonotic_rank", "blast", "kNN"]:
        if model_col not in excel_df.columns:
            print(f"  WARNING: {model_col} not found in Excel file.")
            continue

        score = fill_by_id(out, excel_df, id_col, model_col, model_col)
        if refseq_col:
            score = overlay_missing(
                score,
                fill_by_id(out, excel_df, refseq_col, model_col, model_col),
            )
        score = overlay_missing(
            score,
            fill_by_id(out, excel_df, "base_id", model_col, model_col),
        )
        out[model_col] = pd.to_numeric(score, errors="coerce")

    return out


# Add evhost scores step used by this workflow.
def add_evhost_scores(novel_future: pd.DataFrame) -> pd.DataFrame:
    out = novel_future.copy()
    out["BioMLP_Fusion"] = np.nan

    pred_parts = []
    for path in EVHOST_PREDICTION_PATHS:
        if os.path.exists(path):
            pred_parts.append(pd.read_csv(path))
        else:
            print(f"  WARNING: EVHost prediction file not found: {path}")
    if not pred_parts:
        return out

    pred_df = pd.concat(pred_parts, ignore_index=True, sort=False).copy()
    pred_id_col = first_existing_column(
        pred_df,
        ["ID", "id", "Accession", "accession", "sequence_id", "seq_id"],
    )
    score_col = first_existing_column(
        pred_df,
        ["prob_human", "BioMLP_Fusion", "prediction", "pred", "predicted_label", "predict"],
    )
    if pred_id_col is None or score_col is None:
        print("  WARNING: Could not identify EVHost ID or prediction column.")
        return out

    pred_df[pred_id_col] = pred_df[pred_id_col].astype(str).str.strip()
    pred_df["base_id"] = pred_df[pred_id_col].map(base_id)
    pred_df = pred_df.drop_duplicates(subset=[pred_id_col], keep="first")

    score = fill_by_id(out, pred_df, pred_id_col, score_col, "BioMLP_Fusion")
    score = overlay_missing(
        score,
        fill_by_id(out, pred_df, "base_id", score_col, "BioMLP_Fusion"),
    )
    out["BioMLP_Fusion"] = pd.to_numeric(score, errors="coerce")
    return out


# Attach model scores step used by this workflow.
def attach_model_scores(novel_future: pd.DataFrame) -> pd.DataFrame:
    scored = add_excel_model_scores(novel_future)
    scored = add_evhost_scores(scored)

    front_cols = [
        col
        for col in [
            "ID",
            "base_id",
            "Species",
            "Species_group",
            "Family",
            "Genus",
            "label",
            "dataset_split",
        ]
        if col in scored.columns
    ]
    remaining_cols = [col for col in scored.columns if col not in front_cols + MODEL_COLUMNS]
    return scored[front_cols + MODEL_COLUMNS + remaining_cols].copy()


# Filter to model score intersection step used by this workflow.
def filter_to_model_score_intersection(scored_df: pd.DataFrame) -> pd.DataFrame:
    model_cols = [col for col in MODEL_COLUMNS if col in scored_df.columns]
    if not model_cols:
        return scored_df.head(0).copy()
    out = scored_df.copy()
    for col in model_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    keep_mask = out[model_cols].notna().all(axis=1)
    return out[keep_mask].reset_index(drop=True)


# Summarize by model step used by this workflow.
def summarize_by_model(scored_df: pd.DataFrame) -> pd.DataFrame:
    label = pd.to_numeric(scored_df["label"], errors="coerce")
    rows = []

    for model_col in MODEL_COLUMNS:
        if model_col not in scored_df.columns:
            continue
        score = pd.to_numeric(scored_df[model_col], errors="coerce")
        valid = score.notna()
        pred_positive = valid & (score >= THRESHOLD)
        pred_negative = valid & (score < THRESHOLD)
        label_positive = label == 1
        label_negative = label == 0

        n_scored = int(valid.sum())
        positive_evaluable = int((label_positive & valid).sum())
        positive_predicted_positive = int((label_positive & pred_positive).sum())
        rows.append(
            {
                "model": MODEL_DISPLAY.get(model_col, model_col),
                "model_column": model_col,
                "threshold": THRESHOLD,
                "n_novel_future_samples": int(len(scored_df)),
                "n_scored": n_scored,
                "n_missing_score": int((~valid).sum()),
                "n_predicted_positive": int(pred_positive.sum()),
                "n_predicted_negative": int(pred_negative.sum()),
                "predicted_positive_rate": (
                    float(pred_positive.sum() / n_scored) if n_scored > 0 else np.nan
                ),
                "n_original_label_positive": int(label_positive.sum()),
                "n_original_label_negative": int(label_negative.sum()),
                "n_positive_evaluable": positive_evaluable,
                "positive_label_predicted_positive": positive_predicted_positive,
                "positive_label_predicted_negative": int((label_positive & pred_negative).sum()),
                "positive_label_missing_score": int((label_positive & ~valid).sum()),
                "recall_on_positive_labels": (
                    float(positive_predicted_positive / positive_evaluable)
                    if positive_evaluable > 0
                    else np.nan
                ),
                "negative_label_predicted_positive": int((label_negative & pred_positive).sum()),
                "negative_label_predicted_negative": int((label_negative & pred_negative).sum()),
                "label_missing_predicted_positive": int((label.isna() & pred_positive).sum()),
                "label_missing_predicted_negative": int((label.isna() & pred_negative).sum()),
            }
        )

    return pd.DataFrame(rows)
    """Build per-species prediction probabilities for each model."""
    rows: List[Dict[str, object]] = []
    group_col = "Species_group" if "Species_group" in scored_df.columns else "Species"
    species_order = (
        scored_df.groupby(group_col, dropna=False)
        .size()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )
    model_order = [col for col in MODEL_COLUMNS if col in scored_df.columns]

    for species in species_order:
        group = scored_df[scored_df[group_col].astype(str) == species].copy()
        label = pd.to_numeric(group["label"], errors="coerce")
        label_positive = label == 1

        for model_col in model_order:
            score = pd.to_numeric(group[model_col], errors="coerce")
            valid_positive = label_positive & score.notna()
            pred_positive = valid_positive & (score >= THRESHOLD)
            n_positive_evaluable = int(valid_positive.sum())
            n_recognized_samples = int(pred_positive.sum())
            mean_prediction_probability = (
                float(score.loc[valid_positive].mean())
                if n_positive_evaluable > 0
                else np.nan
            )
            rows.append(
                {
                    "Species": species,
                    "n_original_species": int(group["Species"].astype(str).nunique()) if "Species" in group.columns else 1,
                    "original_species": "; ".join(sorted(group["Species"].astype(str).unique())) if "Species" in group.columns else species,
                    "model": MODEL_DISPLAY.get(model_col, model_col),
                    "model_column": model_col,
                    "n_future_samples": int(len(group)),
                    "n_label_positive": int(label_positive.sum()),
                    "n_positive_evaluable": n_positive_evaluable,
                    "n_recognized_positive_samples": n_recognized_samples,
                    "mean_prediction_probability": mean_prediction_probability,
                    "recognition_rate": (
                        float(n_recognized_samples / n_positive_evaluable)
                        if n_positive_evaluable > 0
                        else np.nan
                    ),
                    "recognized": int(n_recognized_samples > 0) if n_positive_evaluable > 0 else np.nan,
                    "recognition_label": (
                        f"{n_recognized_samples}/{n_positive_evaluable}"
                        if n_positive_evaluable > 0
                        else ""
                    ),
                }
            )

    return pd.DataFrame(rows)


# Plot model prediction counts step used by this workflow.


# Plot model recall summary step used by this workflow.


# Plot a color-only heatmap of per-species recognition rates.
def build_species_model_recognition_heatmap_df(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Per-species prediction probabilities for each model."""
    rows = []
    group_col = "Species_group" if "Species_group" in scored_df.columns else "Species"
    species_order = (
        scored_df.groupby(group_col, dropna=False)
        .size()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )
    model_order = [col for col in MODEL_COLUMNS if col in scored_df.columns]

    for species in species_order:
        group = scored_df[scored_df[group_col].astype(str) == species].copy()
        label = pd.to_numeric(group["label"], errors="coerce")
        label_positive = label == 1

        for model_col in model_order:
            score = pd.to_numeric(group[model_col], errors="coerce")
            valid_positive = label_positive & score.notna()
            pred_positive = valid_positive & (score >= THRESHOLD)
            n_positive_evaluable = int(valid_positive.sum())
            n_recognized_samples = int(pred_positive.sum())
            mean_prediction_probability = (
                float(score.loc[valid_positive].mean())
                if n_positive_evaluable > 0
                else np.nan
            )
            rows.append({
                "Species": species,
                "n_original_species": (
                    int(group["Species"].astype(str).nunique()) if "Species" in group.columns else 1
                ),
                "original_species": (
                    "; ".join(sorted(group["Species"].astype(str).unique()))
                    if "Species" in group.columns else species
                ),
                "model": MODEL_DISPLAY.get(model_col, model_col),
                "model_column": model_col,
                "n_future_samples": int(len(group)),
                "n_label_positive": int(label_positive.sum()),
                "n_positive_evaluable": n_positive_evaluable,
                "n_recognized_positive_samples": n_recognized_samples,
                "mean_prediction_probability": mean_prediction_probability,
                "recognition_rate": (
                    float(n_recognized_samples / n_positive_evaluable)
                    if n_positive_evaluable > 0 else np.nan
                ),
                "recognized": (
                    int(n_recognized_samples > 0) if n_positive_evaluable > 0 else np.nan
                ),
                "recognition_label": (
                    f"{n_recognized_samples}/{n_positive_evaluable}"
                    if n_positive_evaluable > 0 else ""
                ),
            })

    return pd.DataFrame(rows)


def plot_species_model_recognition_heatmap(
    recognition_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot a color-only heatmap of per-species recognition rates."""
    if len(recognition_df) == 0:
        return

    species_order = recognition_df["Species"].drop_duplicates().tolist()
    model_cols = [col for col in MODEL_COLUMNS if col in set(recognition_df["model_column"])]
    model_labels = [
        MODEL_PLOT_DISPLAY.get(col, MODEL_DISPLAY.get(col, col))
        for col in model_cols
    ]

    heatmap_df = (
        recognition_df.pivot(index="Species", columns="model_column", values="mean_prediction_probability")
        .reindex(index=species_order, columns=model_cols)
    )
    masked_values = np.ma.masked_invalid(heatmap_df.to_numpy(dtype=float))

    cmap = PREDICTION_PROBABILITY_CMAP.copy()
    cmap.set_bad("#e6e8ea")

    n_species = len(species_order)
    n_models = len(model_cols)
    fig_width_cm = max(10.4, 4.6 + n_models * 1.0)
    fig_height_cm = max(6.0, 1.8 + n_species * 0.56)
    fig, ax = plt.subplots(
        figsize=figure_size_from_cm(fig_width_cm, fig_height_cm),
        facecolor="white",
    )

    mesh = ax.pcolormesh(
        np.arange(n_models + 1),
        np.arange(n_species + 1),
        masked_values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        edgecolors="none",
        linewidth=0.0,
        shading="flat",
        antialiased=False,
    )

    ax.set_xlim(0, n_models)
    ax.set_ylim(n_species, 0)
    ax.set_xticks(np.arange(n_models) + 0.5)
    ax.set_yticks(np.arange(n_species) + 0.5)
    ax.set_yticklabels(species_order, fontsize=6, ha="right")
    for label in ax.get_yticklabels():
        label.set_clip_on(False)
    apply_editable_xticklabels(
        ax,
        model_labels,
        fontsize=6,
        rotation=42,
        color=TEXT_COLOR,
        y=-0.050,
        ha="right",
    )
    ax.tick_params(axis="both", length=0, colors=TEXT_COLOR)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.032, pad=0.025, ticks=[0, 0.5, 1])
    cbar.set_label("Prediction probability", fontsize=7, color=TEXT_COLOR)
    cbar.ax.tick_params(labelsize=6, colors=TEXT_COLOR, length=2)
    cbar.outline.set_linewidth(0.45)

    ax.set_title("Future-only human-positive species/groups recognized by each model", fontsize=7.5, pad=8)
    fig.subplots_adjust(left=0.40, right=0.90, top=0.92, bottom=0.25)
    save_figure_with_pdf(fig, output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# Compact manuscript heatmap: one species column, with dots for label=0 correctness.


# Plot species correct prediction heatmap step used by this workflow.


# Run the script workflow from data loading through output generation.
def main() -> None:
    print("=" * 72)
    print("Novel Future Species Model Predictions")
    print("=" * 72)
    ensure_dir(OUTPUT_DIR)

    print("\n[1/4] Loading original metadata...")
    meta_df = load_original_metadata()
    print(f"  Total metadata samples: {len(meta_df)}")
    print(f"  Past samples: {(meta_df['dataset_split'] == 'past').sum()}")
    print(f"  Future samples: {(meta_df['dataset_split'] == 'future').sum()}")

    print("\n[2/4] Selecting future-only species/groups with at least one label=1 sample...")
    novel_future, species_summary = select_novel_future_positive_species_samples(meta_df)
    species_path = os.path.join(OUTPUT_DIR, "novel_future_positive_species.csv")
    species_summary.to_csv(species_path, index=False)
    print(f"  Future-only label-positive species/groups: {len(species_summary)}")
    print(f"  Matching future samples: {len(novel_future)}")
    print(f"  Saved: {species_path}")

    print("\n[3/4] Attaching model scores...")
    scored_df = attach_model_scores(novel_future)
    sample_path = os.path.join(OUTPUT_DIR, "novel_future_samples_with_model_scores.csv")
    scored_df.to_csv(sample_path, index=False)
    print(f"  Saved: {sample_path}")

    for model_col in MODEL_COLUMNS:
        if model_col in scored_df.columns:
            n_scored = pd.to_numeric(scored_df[model_col], errors="coerce").notna().sum()
            print(f"  {MODEL_DISPLAY.get(model_col, model_col)}: {n_scored}/{len(scored_df)} scored")

    common_scored_df = filter_to_model_score_intersection(scored_df)
    common_sample_path = os.path.join(OUTPUT_DIR, "novel_future_samples_model_score_intersection.csv")
    common_scored_df.to_csv(common_sample_path, index=False)
    print(f"  Model-score intersection samples: {len(common_scored_df)}/{len(scored_df)}")
    print(f"  Saved: {common_sample_path}")

    print("\n[4/4] Summarizing predictions...")
    model_summary = summarize_by_model(common_scored_df)

    recognition_df = build_species_model_recognition_heatmap_df(common_scored_df)
    recognition_summary_path = os.path.join(OUTPUT_DIR, "novel_future_species_model_recognition_heatmap_summary.csv")
    recognition_df.to_csv(recognition_summary_path, index=False)
    print(f"  Saved: {recognition_summary_path}")

    recognition_plot_path = os.path.join(OUTPUT_DIR, "novel_future_species_model_recognition_heatmap.png")
    plot_species_model_recognition_heatmap(recognition_df, recognition_plot_path)
    print(f"  Saved: {recognition_plot_path}")

    print("\nModel prediction counts:")
    display_cols = [
        "model",
        "n_scored",
        "n_positive_evaluable",
        "positive_label_predicted_positive",
        "recall_on_positive_labels",
        "n_predicted_positive",
        "n_predicted_negative",
        "positive_label_predicted_negative",
        "negative_label_predicted_positive",
        "negative_label_predicted_negative",
    ]
    print(model_summary[display_cols].to_string(index=False))

    print("\nSaved under:")
    print(f"  {OUTPUT_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()

