#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot ablation study results for BioMLP-only, Embedding-only, and Fusion models.

Two evaluations are produced:

1. All Future panel: every model is scored on the common comparable subset
   (F1/AUC figure plus the long-format metrics and fairness tables).
2. Post-2018 panel: confirmed post-2018 novel human-infecting species groups
   (positives) versus sampled clear-negative controls (negatives), reported as
   per-class accuracy with optional negative-sampling replicates. This panel
   replaces the former sarbecovirus class-recall figure.

Inputs (defaults follow the data/README.md layout under EVHOST_DATA_ROOT /
EVHOST_OUTPUT_ROOT; analysis-specific EVHOST_* variables take precedence):
  - bert_infect_dataset/all_future_data_compare.xlsx
    (EVHOST_ALL_FUTURE_EXCEL): BERT-infect comparison workbook.
  - results_future_pu_meanpool_fusion_biomlp/all_future_predictions.csv
    (EVHOST_ALL_FUTURE_PU_RESULTS): EVHost(PU) future predictions; also the
    source of the BioMLP_Fusion scores on the post-2018 reference set.
  - results_future_binary_fusion_unified_biomlp/all_future_predictions.csv:
    EVHost(BC) future predictions, used when present.
  - external/ablation/...: BioMLP-only and embedding-only prediction tables.
  - post2018_species_table.csv (bundled; override with
    EVHOST_POST2018_SPECIES_TABLE): post-2018 emergence species table; the
    positive species groups are the seven audited Fig-3a novel taxa
    (POST2018_EXPECTED_GROUPS, selected by Species_group membership rather
    than the truly_post_2018 flag), and their member species names come from
    species_names_in_group.
  - bert_infect_dataset/000_supplementary_table_2.txt and
    bert_infect_dataset/000_supplementary_table_4.txt: BERT-infect metadata
    used to attach species names to common-subset accessions.
  - post2018_positive_clear_negative_comparison/
    clear_negative_future_candidate_metadata.csv (EVHOST_POST2018_CANDIDATES):
    deterministic clear-negative candidate table (ID and _base_id columns)
    produced by the post-2018 comparison workflow.

Outputs:
  - ablation_all_future_f1_auc.png/.pdf
  - ablation_results_long.csv (All Future rows)
  - ablation_fairness_check.csv
  - ablation_post2018_per_class_accuracy.png/.pdf (post-2018 output directory)
  - ablation_post2018_per_class_accuracy_replicates.csv (--replicates > 1)
  - ablation_post2018_per_class_accuracy_summary.csv (--replicates > 1)
"""

import argparse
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
PLOT_DATASETS = ["All Future"]
METRICS = ["F1", "AUC"]

DATASET_DISPLAY_MAPPING = {
    "All Future": "All Future",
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


# Post-2018 reference-set configuration. The positive species groups are the
# audited novel taxa of Fig 3a (2026-11 decision: the curated Fig-3b set uses
# all 7 novel taxa instead of only the literature-confirmed post-2018
# emergences; Anellovirus CY subtype and Brazilian mammarenavirus are
# annotated truly_post_2018 == "no" but belong to the audited novel set, so
# selection filters on the Species_group names); the
# candidates CSV is the deterministic clear-negative product of the post-2018
# comparison workflow that also runs on the common subset.
POST2018_OUTPUT_DIR = os.path.join(
    CONFIG["data_root"], "external/ablation_plots_post2018"
)
POST2018_SPECIES_TABLE_PATH = os.environ.get(
    "EVHOST_POST2018_SPECIES_TABLE",
    os.path.join(CONFIG["data_root"], "post2018_species_table.csv"),
)
POST2018_CANDIDATES_PATH = os.environ.get(
    "EVHOST_POST2018_CANDIDATES",
    os.path.join(CONFIG["output_root"],
                 "post2018_positive_clear_negative_comparison",
                 "clear_negative_future_candidate_metadata.csv"),
)
POST2018_METADATA_PATHS = (
    ("main", os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")),
    ("sars", os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")),
)
POST2018_EXPECTED_GROUPS = {
    "SARS-CoV-2", "Beiji nairovirus", "Langya virus",
    "Human circovirus 1", "Quebec polyomavirus",
    "Anellovirus CY subtype", "Brazilian mammarenavirus",
}
POST2018_EXPECTED_POSITIVES = 113  # 95+10+1+3+2+1+1 by group
POST2018_EXPECTED_POOL = 3459      # clear-negative candidates inside the common subset
POST2018_BASE_SEED = 123
POST2018_REPLICATE_SEED_BASE = 123 * 10000
POST2018_DISPLAY_TITLE = "Post-2018 novel positives vs clear negatives"

_POST2018_COMMON_CACHE = None


# Load post2018 species groups step used by this workflow.
def load_post2018_species_groups():
    """Audited Fig-3a novel species groups and their member species names.

    Reads the upstream post-2018 emergence table and keeps the rows whose
    ``Species_group`` is one of the ``POST2018_EXPECTED_GROUPS`` names (all 7
    audited novel taxa; two of them are flagged ``truly_post_2018 == "no"``
    but belong to the audited novel set, so the flag is not used for
    selection). ``species_names_in_group`` is a semicolon
    separated member list, so verified aliases (for example Human hepatitis
    circovirus rows merged into Human circovirus 1) are matched as members of
    their group instead of being dropped.
    """
    table = pd.read_csv(POST2018_SPECIES_TABLE_PATH)
    yes = table[table["Species_group"].isin(POST2018_EXPECTED_GROUPS)]
    groups = sorted(yes["Species_group"].tolist())
    member_map = {}
    for _, row in yes.iterrows():
        members = {m.strip() for m in str(row["species_names_in_group"]).split(";")
                   if m.strip() and m.strip().lower() != "nan"}
        members.add(row["Species_group"])
        member_map[row["Species_group"]] = members
    print(f"[POST2018] Fig-3a novel species groups from "
          f"{POST2018_SPECIES_TABLE_PATH}: {len(groups)}")
    for group in groups:
        print(f"    - {group}  (members: {sorted(member_map[group])})")
    missing = POST2018_EXPECTED_GROUPS - set(groups)
    if missing:
        raise ValueError(f"Species table missing expected novel groups: {missing}")
    return groups, member_map


# Load metadata species map step used by this workflow.
def load_metadata_species_map():
    """Map accession and base accession to species from the metadata tables.

    SARS-CoV-2 metadata rows are folded onto the single display species
    ``SARS-CoV-2`` so the group member list matches regardless of the source
    naming. The main table is read first, so its names win on collisions.
    """
    id_to_species = {}
    for source_name, path in POST2018_METADATA_PATHS:
        table = pd.read_csv(path, sep="\t", skiprows=4, encoding="latin-1",
                            low_memory=False)
        if "Accession" in table.columns and "ID" not in table.columns:
            table = table.rename(columns={"Accession": "ID"})
        if "ID" not in table.columns or "Species" not in table.columns:
            continue
        for raw_id, raw_species in zip(table["ID"].tolist(), table["Species"].tolist()):
            species = str(raw_species).strip() if pd.notna(raw_species) else ""
            if not species or species.lower() == "nan":
                continue
            if source_name == "sars":
                species = "SARS-CoV-2"
            accession = str(raw_id).strip() if pd.notna(raw_id) else ""
            if not accession or accession.lower() == "nan":
                continue
            id_to_species.setdefault(accession, species)
            id_to_species.setdefault(accession.split(".")[0], species)
    return id_to_species


# Build post2018 common frame step used by this workflow.
def build_post2018_common_frame():
    """Full common comparable subset frame used by the post-2018 reference set.

    Unlike :func:`common_reference_ids` (IDs only, best effort), this frame is
    required: the post-2018 positives, the clear-negative pool, and the fusion
    scores all come from its ``label`` and ``BioMLP_Fusion`` columns, so a
    failure to build it must stop the run instead of degrading silently.
    """
    global _POST2018_COMMON_CACHE
    if _POST2018_COMMON_CACHE is not None:
        return _POST2018_COMMON_CACHE

    excel = pd.read_excel(EXCEL_PATH, sheet_name=0)
    our = pd.read_csv(PU_RESULTS_PATH)
    binary = pd.read_csv(BINARY_RESULTS_PATH) if os.path.exists(BINARY_RESULTS_PATH) else None
    frame = common_subset.build_common_subset(
        our_df=our, excel_df=excel, binary_df=binary, id_column="ID")
    frame = frame.loc[common_subset.common_mask(frame)].reset_index(drop=True)
    print(f"[POST2018] common comparable subset frame: {len(frame)} records")

    _POST2018_COMMON_CACHE = frame
    return frame


# Build post2018 positives step used by this workflow.
def build_post2018_positives(common_df, groups, member_map):
    """Audited novel-taxon positives inside the common subset.

    Species names are attached through the accession/base-accession chain and
    matched against the union of group member names; the expected composition
    (113 records across the seven groups) is enforced so a drifting species
    table fails loudly instead of silently shrinking the positive set.
    """
    species_by_id = load_metadata_species_map()
    virus_ids = common_df["virus_ID"].astype(str).str.strip()
    species = virus_ids.map(species_by_id)
    species = species.fillna(common_df["base_id"].astype(str).str.strip().map(species_by_id))
    species = species.astype(str).str.strip()
    species = species.mask(species.isin(["", "nan", "None"]))

    member_lookup = {member: group for group in groups for member in member_map[group]}
    positives = common_df[
        (common_df["label"] == 1) & species.isin(member_lookup)
    ].copy()
    positives["positive_species_group"] = species.loc[positives.index].map(member_lookup)
    print(f"\n[POST2018] novel positive samples: {len(positives)} "
          f"(expected {POST2018_EXPECTED_POSITIVES} = 95+10+1+3+2+1+1)")
    if len(positives) != POST2018_EXPECTED_POSITIVES:
        raise AssertionError(
            f"positive count {len(positives)} != expected {POST2018_EXPECTED_POSITIVES}")
    composition = (positives.groupby("positive_species_group")["label"]
                   .size().sort_values(ascending=False))
    print("  per-species-group composition:")
    for name, count in composition.items():
        print(f"    {name}: {count}")
    if set(composition.index) != set(groups):
        raise AssertionError(f"positive groups {sorted(composition.index)} != {groups}")
    return positives


# Build post2018 negative pool step used by this workflow.
def build_post2018_negative_pool(common_df):
    """Rebuild the clear-negative pool from the candidates CSV.

    The candidate table is the deterministic product of the post-2018
    comparison workflow (future records of species with no human label in the
    metadata and no human host in VHDB). The pool is the candidates matched
    into the common subset with label 0, deduplicated by base accession; the
    size is asserted so a stale candidates CSV fails instead of shifting the
    sampling frame.
    """
    candidates = pd.read_csv(POST2018_CANDIDATES_PATH)
    candidate_ids = set(candidates["ID"].astype(str).str.strip())
    candidate_ids |= set(candidates["_base_id"].astype(str).str.strip())
    candidate_ids -= {"", "nan"}

    mask = pd.Series(False, index=common_df.index)
    for col in ("virus_ID", "refseq.id"):
        full = common_df[col].astype(str).str.strip()
        base = full.str.split(".").str[0]
        mask |= full.isin(candidate_ids) | base.isin(candidate_ids)
    mask |= common_df["base_id"].astype(str).str.strip().isin(candidate_ids)

    pool = common_df[mask & (common_df["label"] == 0)].copy()
    pool["label"] = 0
    pool = pool.drop_duplicates("base_id", keep="first").reset_index(drop=True)
    print(f"\n[POST2018] clear-negative pool rebuilt from candidates CSV: {len(pool)} "
          f"(expected {POST2018_EXPECTED_POOL})")
    if len(pool) != POST2018_EXPECTED_POOL:
        raise AssertionError(
            f"rebuilt negative pool {len(pool)} != {POST2018_EXPECTED_POOL}; "
            "candidates CSV out of sync with the post-2018 comparison workflow")
    return pool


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


# Build post2018 reference table step used by this workflow.
def build_post2018_reference(positives, negatives):
    """Reference table for one draw: fixed positives plus sampled negatives.

    ``compare_label`` is the evaluation ground truth (1 = post-2018 novel
    positive, 0 = clear negative); ``BioMLP_Fusion`` carries the EVHost(PU)
    score from the common subset so the fusion model is scored on exactly the
    reference rows.
    """
    df = pd.concat([positives, negatives], ignore_index=True, sort=False)
    df["compare_label"] = pd.to_numeric(df["label"], errors="coerce").astype(int)
    reference = pd.DataFrame({
        "Compare_Row": np.arange(len(df)),
        "Compare_ID": df["virus_ID"].astype(str).str.strip(),
        "ID_norm": df["virus_ID"].astype(str).str.strip().str.split(".").str[0],
        "compare_label": df["compare_label"],
        "BioMLP_Fusion": pd.to_numeric(df["BioMLP_Fusion"], errors="coerce"),
    }).reset_index(drop=True)
    return reference


# Load post2018 prediction frames step used by this workflow.
def load_post2018_prediction_frames():
    """Wide future prediction pools of the two frame-matched ablation models.

    The BioMLP + Embedding model is scored from the reference table's
    BioMLP_Fusion column instead, mirroring how the common subset anchors it.
    """
    return {
        model: load_prediction_frame(model, "All Future")
        for model in ("BioMLP Only", "Embedding Only")
    }


# Post2018 coverage filter step used by this workflow.
def post2018_coverage_filter(positives, pool, frames):
    """Coverage hard check: every positive must be scored, then filter the pool.

    Positives missing from either prediction frame abort the run (positives
    are never dropped silently); the negative pool is restricted to records
    scored by both frames before any sampling happens.
    """
    print("\n[POST2018] ablation prediction-frame coverage check")
    missing_fusion = int(positives["BioMLP_Fusion"].isna().sum())
    print(f"  BioMLP + Embedding : positives covered "
          f"{len(positives) - missing_fusion}/{len(positives)} "
          f"(reference BioMLP_Fusion column)")
    if missing_fusion:
        raise AssertionError("fusion scores missing for post-2018 positives")

    pos_ids = positives["virus_ID"].astype(str).str.strip()
    pos_base = pos_ids.str.split(".").str[0]
    pool_ids = pool["virus_ID"].astype(str).str.strip()
    pool_base = pool["base_id"].astype(str).str.strip()
    pool_mask = pd.Series(True, index=pool.index)
    for model, frame in frames.items():
        exact = set(frame["ID"].astype(str).str.strip())
        base = set(frame["ID_norm"].astype(str).str.strip())
        pos_hit = pos_ids.isin(exact) | pos_base.isin(base)
        pool_hit = pool_ids.isin(exact) | pool_base.isin(base)
        print(f"  {model:17s}: positives covered {int(pos_hit.sum())}/{len(positives)}; "
              f"pool covered {int(pool_hit.sum())}/{len(pool)}")
        if int(pos_hit.sum()) != len(positives):
            missing = pos_ids.loc[~pos_hit].tolist()
            raise AssertionError(
                f"{model} predictions missing {int((~pos_hit).sum())} post-2018 "
                f"positives (e.g. {missing[:10]}); refusing to drop positives silently")
        pool_mask &= pool_hit
    covered = pool[pool_mask].reset_index(drop=True)
    print(f"  negative pool after coverage filter: {len(covered)} (from {len(pool)})")
    if len(covered) < len(positives):
        raise AssertionError("covered negative pool smaller than positive count")
    return covered


# Evaluate post2018 reference step used by this workflow.
def evaluate_post2018_reference(reference, frames):
    """Per-class accuracy of every model on one post-2018 reference draw.

    Frame models are matched by exact accession first, then base accession;
    the fusion model reads the reference BioMLP_Fusion column. Negative-class
    accuracy is 1 - FPR and positive-class accuracy is the recall, both from
    compute_ablation_metrics at the standard threshold.
    """
    y_true = reference["compare_label"].to_numpy()
    rows = {}
    for model, frame in frames.items():
        exact_scores = dict(zip(
            frame["ID"].astype(str).str.strip(), frame["prob_human"].astype(float)))
        base_scores = dict(zip(
            frame["ID_norm"].astype(str).str.strip(), frame["prob_human"].astype(float)))
        prob = reference["Compare_ID"].map(exact_scores)
        prob = prob.fillna(reference["ID_norm"].map(base_scores))
        n_missing = int(prob.isna().sum())
        if n_missing:
            raise AssertionError(
                f"{model} scores missing for {n_missing} post-2018 reference rows")
        metrics = compute_ablation_metrics(y_true, prob.to_numpy(dtype=float))
        rows[model] = {
            "neg_accuracy": float(metrics["Unknown_Predicted_Unknown_Rate"]),
            "pos_accuracy": float(metrics["Human_Predicted_Human_Rate"]),
        }
    fusion_prob = pd.to_numeric(
        reference["BioMLP_Fusion"], errors="coerce").to_numpy(dtype=float)
    metrics = compute_ablation_metrics(y_true, fusion_prob)
    rows["BioMLP + Embedding"] = {
        "neg_accuracy": float(metrics["Unknown_Predicted_Unknown_Rate"]),
        "pos_accuracy": float(metrics["Human_Predicted_Human_Rate"]),
    }
    return rows


# Run post2018 replicates step used by this workflow.
def run_post2018_replicates(positives, pool, frames, n_replicates):
    """Independent negative draws (seeds 123*10000+r), per-class accuracy only."""
    n_pos = len(positives)
    rows = []
    for r in range(n_replicates):
        seed = POST2018_REPLICATE_SEED_BASE + r
        neg_r = pool.sample(n=n_pos, random_state=seed).copy()
        reference_r = build_post2018_reference(positives, neg_r)
        metrics = evaluate_post2018_reference(reference_r, frames)
        for model, met in metrics.items():
            rows.append({"replicate": r, "seed": seed, "model": model,
                         "n_positive": n_pos, "n_negative": len(neg_r),
                         "neg_accuracy": met["neg_accuracy"],
                         "pos_accuracy": met["pos_accuracy"]})
        if (r + 1) % 10 == 0 or r == 0:
            print(f"  replicate {r + 1}/{n_replicates} done (seed={seed})")
    rep = pd.DataFrame(rows)
    out_path = os.path.join(
        POST2018_OUTPUT_DIR, "ablation_post2018_per_class_accuracy_replicates.csv")
    rep.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(rep)} rows = {n_replicates} x {len(MODELS)})")
    return rep


# Summarize post2018 replicates step used by this workflow.
def summarize_post2018_replicates(rep):
    """Mean/sd/normal-approximation 95% CI per model and metric (six rows)."""
    rows = []
    for model, group in rep.groupby("model", sort=False):
        for metric in ("neg_accuracy", "pos_accuracy"):
            values = group[metric].to_numpy(dtype=float)
            sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ci = 1.96 * sd / np.sqrt(len(values))
            rows.append({"model": model, "metric": metric, "n_replicates": len(values),
                         "mean": float(values.mean()), "sd": sd,
                         "ci95_lo": float(values.mean() - ci),
                         "ci95_hi": float(values.mean() + ci),
                         "ci_method": "normal approximation: mean +/- 1.96*sd/sqrt(R)"})
    summary = pd.DataFrame(rows)
    # Positives are fixed across replicates, so their accuracy must be constant.
    max_pos_sd = float(summary.loc[summary["metric"] == "pos_accuracy", "sd"].max())
    print(f"[POST2018] pos_accuracy sd across replicates (must be ~0): "
          f"max={max_pos_sd:.3e}")
    if max_pos_sd >= 1e-9:
        raise AssertionError(
            f"pos_accuracy varies across replicates (max sd={max_pos_sd}); "
            "positives must be fixed")
    out_path = os.path.join(
        POST2018_OUTPUT_DIR, "ablation_post2018_per_class_accuracy_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")
    print("\n[POST2018] per-class accuracy on the post-2018 set (mean +/- sd):")
    for model in rep["model"].unique():
        neg = summary[(summary["model"] == model)
                      & (summary["metric"] == "neg_accuracy")].iloc[0]
        pos = summary[(summary["model"] == model)
                      & (summary["metric"] == "pos_accuracy")].iloc[0]
        print(f"  {model:20s} neg={neg['mean']:.4f}+/-{neg['sd']:.4f}  "
              f"pos={pos['mean']:.4f}+/-{pos['sd']:.4f}")
    return summary


# Post2018 stats from summary step used by this workflow.
def post2018_stats_from_summary(summary):
    stats = {}
    for model in summary["model"].unique():
        neg = summary[(summary["model"] == model)
                      & (summary["metric"] == "neg_accuracy")].iloc[0]
        pos = summary[(summary["model"] == model)
                      & (summary["metric"] == "pos_accuracy")].iloc[0]
        stats[model] = {"neg_mean": neg["mean"], "neg_sd": neg["sd"],
                        "pos_mean": pos["mean"], "pos_sd": pos["sd"]}
    return stats


# Post2018 stats from single run step used by this workflow.
def post2018_stats_from_single(metrics):
    return {model: {"neg_mean": values["neg_accuracy"], "neg_sd": 0.0,
                    "pos_mean": values["pos_accuracy"], "pos_sd": 0.0}
            for model, values in metrics.items()}


# Plot post2018 per-class accuracy step used by this workflow.
def plot_post2018_per_class_accuracy(stats, out_path):
    """Per-class accuracy bars on the post-2018 set (mean + sd error bars)."""
    fig, ax = plt.subplots(
        figsize=figure_size_from_cm(11.0, 7.6),
        facecolor=FACECOLOR,
    )
    x = np.arange(len(MODELS))
    width = 0.34
    neg_mean = [stats[model]["neg_mean"] for model in MODELS]
    neg_sd = [stats[model]["neg_sd"] for model in MODELS]
    pos_mean = [stats[model]["pos_mean"] for model in MODELS]
    pos_sd = [stats[model]["pos_sd"] for model in MODELS]
    error_kw = dict(linewidth=0.6, capsize=1.5, ecolor="#333333", zorder=4)
    bars_neg = ax.bar(
        x - width / 2,
        neg_mean,
        width,
        label="Negative-control sequences",
        color="#0072B2",
        alpha=0.88,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
        yerr=neg_sd,
        error_kw=error_kw,
    )
    bars_pos = ax.bar(
        x + width / 2,
        pos_mean,
        width,
        label="Human-infecting sequences",
        color="#E69F00",
        alpha=0.88,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
        yerr=pos_sd,
        error_kw=error_kw,
    )
    value_label_offset = 0.030
    for bars, sds in ((bars_neg, neg_sd), (bars_pos, pos_sd)):
        for bar, sd in zip(bars, sds):
            height = bar.get_height()
            if np.isnan(height):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(height + sd + value_label_offset, 1.045),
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
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel("Per-class accuracy", fontsize=AXIS_LABEL_SIZE, color=LABEL_COLOR)
    ax.set_title(
        POST2018_DISPLAY_TITLE,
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


# Run the post2018 evaluation from reference construction to figure output.
def run_post2018_evaluation(n_replicates):
    """Build the post-2018 reference set and produce the per-class accuracy outputs."""
    os.makedirs(POST2018_OUTPUT_DIR, exist_ok=True)
    groups, member_map = load_post2018_species_groups()
    common_df = build_post2018_common_frame()
    positives = build_post2018_positives(common_df, groups, member_map)
    pool = build_post2018_negative_pool(common_df)
    frames = load_post2018_prediction_frames()
    covered_pool = post2018_coverage_filter(positives, pool, frames)

    # Representative draw used by the figure; seed 123 samples from the fully
    # covered pool so every reference row has all three model scores.
    negatives = covered_pool.sample(
        n=len(positives), random_state=POST2018_BASE_SEED).copy()
    reference = build_post2018_reference(positives, negatives)
    print(f"\n[POST2018] reference set: {len(reference)} rows "
          f"({int((reference['compare_label'] == 1).sum())} positives / "
          f"{int((reference['compare_label'] == 0).sum())} negatives, "
          f"seed={POST2018_BASE_SEED})")

    if n_replicates > 1:
        print(f"\n[POST2018] {n_replicates} independent negative samplings from the "
              f"covered pool ({len(covered_pool)}), seeds 123*10000+r ...")
        rep = run_post2018_replicates(positives, covered_pool, frames, n_replicates)
        summary = summarize_post2018_replicates(rep)
        stats = post2018_stats_from_summary(summary)
    else:
        stats = post2018_stats_from_single(
            evaluate_post2018_reference(reference, frames))

    plot_path = os.path.join(
        POST2018_OUTPUT_DIR, "ablation_post2018_per_class_accuracy.png")
    plot_post2018_per_class_accuracy(stats, plot_path)
    print(f"Saved post-2018 figure: {plot_path} and {os.path.splitext(plot_path)[0]}.pdf")
    return stats


# Plot error complementarity step used by this workflow.


# Run the script workflow from data loading through output generation.
def main():
    parser = argparse.ArgumentParser(
        description="Plot ablation results (All Future panel plus the post-2018 "
                    "novel-set per-class accuracy panel)")
    parser.add_argument(
        "--replicates", type=int, default=1,
        help="post-2018 negative-sampling replicates; 1 = single run (seed 123), "
             "R>1 adds R independent draws (seeds 123*10000+r) and writes the "
             "replicate/summary CSVs")
    args = parser.parse_args()
    if args.replicates < 1:
        raise ValueError("--replicates must be >= 1")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, fairness_df, aligned_by_dataset = build_aligned_ablation_table()

    csv_path = os.path.join(OUTPUT_DIR, "ablation_results_long.csv")
    fairness_path = os.path.join(OUTPUT_DIR, "ablation_fairness_check.csv")
    all_future_plot_path = os.path.join(OUTPUT_DIR, "ablation_all_future_f1_auc.png")

    df.to_csv(csv_path, index=False)
    fairness_df.to_csv(fairness_path, index=False)
    plot_all_future_f1_auc(df, all_future_plot_path)
    run_post2018_evaluation(args.replicates)

    print("=" * 68)
    print(f"Ablation plots generated with aligned IDs and threshold={THRESHOLD}")
    print("=" * 68)
    print(f"Saved table: {csv_path}")
    print(f"Saved fairness check: {fairness_path}")
    print(f"Saved All Future figure: {all_future_plot_path} and {os.path.splitext(all_future_plot_path)[0]}.pdf")
    print("\nFairness summary:")
    print(fairness_df.to_string(index=False))


if __name__ == "__main__":
    main()


