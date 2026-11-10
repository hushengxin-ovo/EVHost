# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model predictions for novel future species/groups on the common comparable subset.

This revision of the novel-future-species evaluation changes only the sample
pool. The earlier revision started from every ``dataset == 'future'`` row of
supplementary table 2 and then kept the rows where the seven analysis model
scores intersect. This revision starts from the *common comparable subset* -
the cohort of future sequences for which every compared model produced a
score - so each model is evaluated on exactly the same sequences.

Cohort construction
    The subset is built with :mod:`evhost.common_subset` (documented in
    ``data/README.md``): the frame is anchored on the EVHost future prediction
    tables, baseline scores are attached from the BERT-infect comparison
    workbook through the ``virus_ID`` -> base -> ``refseq.id`` -> base matching
    chain, and rows missing any compared model's score are dropped. With the
    binary EVHost result table available, the mask requires all eight
    ``common_subset.MODEL_COLUMNS`` (six baselines, EVHost PU
    ``BioMLP_Fusion``, EVHost BC ``BioMLP_Binary``); without that table the
    mask falls back to the seven columns actually analysed here. The cluster
    revision this port follows (``common_subset_v2``; 15,735 rows / 6,748
    positives, eight score columns all non-NaN) used the same construction at
    an earlier data version, so exact counts depend on the supplied prediction
    tables.

Species annotation and novelty definition
    Species names are still taken from the original metadata (BERT-infect
    supplementary table 2 + table 4) exactly as in the earlier revision, so
    species/group names stay comparable across revisions. A species group is
    "novel" when its group name never occurs in the past split of that
    metadata and at least one of its subset rows has ``label == 1``. Audited
    false-novel groups are then dropped and the two HCirV-1 names are merged
    (see ``CURATED_DROP_GROUPS`` / ``HCIRV_GROUPS``).

Inputs (locations under ``EVHOST_DATA_ROOT`` unless noted; see the
"External analysis data" section of ``data/README.md``):
    - ``external/bert_infect/000_supplementary_table_2.txt``: main metadata
      with past/future splits (external, user-provided).
    - ``external/bert_infect/000_supplementary_table_4.txt``: SARS-CoV-2
      metadata (external, user-provided).
    - ``external/bert_infect/all_future_data_compare.xlsx``: BERT-infect
      comparison workbook with baseline scores (external, user-provided;
      overridable with ``EVHOST_ALL_FUTURE_EXCEL``).
    - ``external/predictions/all_future_predictions.csv``: full EVHost (PU)
      future candidate pool (external, user-provided; the bundled
      ``data/all_future_predictions.csv`` is the released 22,167-row result
      table, not the candidate pool).
    - ``external/predictions/sars_cov_2_predictions.csv``: full EVHost (PU)
      prediction table for the SARS-CoV-2 special subset (external,
      user-provided; the bundled ``data/sars_cov_2_predictions.csv`` is the
      curated 195-record test set).
    - Optional, enables the eight-column mask:
      ``EVHOST_ALL_FUTURE_BINARY_RESULTS`` or
      ``$EVHOST_OUTPUT_ROOT/results_future_binary_fusion_unified_biomlp/all_future_predictions.csv``
      (EVHost BC predictions).
    - Optional, only for the legacy-vs-common comparison table:
      ``$EVHOST_DATA_ROOT/compare_results/false_positive_analysis/novel_future_species_model_predictions/novel_future_model_prediction_summary.csv``
      written by the earlier full-future revision of this analysis.

Outputs (under
``$EVHOST_OUTPUT_ROOT/compare_results/false_positive_analysis/novel_future_species_model_predictions_common``):
    - ``novel_future_samples_common.csv``
    - ``novel_future_model_prediction_summary_common.csv``
    - ``novel_future_species_model_prediction_counts_common.csv``
    - ``novel_future_species_correct_prediction_heatmap_summary_common.csv``
    - ``novel_future_species_model_recognition_heatmap_summary_common.csv``
    - ``novel_future_model_recall_common.png`` (+ same-name ``.pdf``)
    - ``novel_future_species_model_recognition_heatmap_common.png`` (+
      ``.pdf`` and ``.svg``)
    - ``novel_future_species_correct_prediction_heatmap_common.png`` (+
      same-name ``.pdf``)
    - ``novel_future_original_vs_common.csv`` (only when the legacy summary
      above exists)
    - ``novel_future_per_model_positive_species_common.csv``

The recognition probability heatmap is drawn locally in this module (mm-based
layout, denominator-annotated row labels, fully vectorised export); the
remaining summaries reuse the functions of the earlier revision of this
script. ``summarize_by_species_and_model``,
``build_species_correct_prediction_heatmap_df``,
``plot_species_correct_prediction_heatmap``, ``plot_model_recall_summary``,
and ``get_model_threshold`` are reconstructions: the cluster original of this
port reused them from a sibling script that was not distributed, so only
their call signatures and output file names could be taken over verbatim.

``--plot-only [--summary PATH]`` redraws only the recognition heatmap from an
existing summary CSV without touching any other output.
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
# 1. Build the common comparable subset from the EVHost future predictions and
#    the BERT-infect comparison workbook.
# 2. Annotate species from the original metadata, keep novel future species
#    groups (absent from the past split, at least one label=1 sample), and
#    apply the audited curation drops/merges.
# 3. Save per-model and per-species summaries and the recognition,
#    correct-prediction, and recall figures.


import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from evhost import common_subset
from evhost.data import base_id, first_existing_column
from evhost.plotting import figure_size_from_cm, save_figure_with_pdf


# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
METADATA_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_2.txt")
)
SARS_META_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_4.txt")
)
EXCEL_PATH = os.environ.get(
    "EVHOST_ALL_FUTURE_EXCEL",
    os.path.join(CONFIG["data_root"], "external/bert_infect/all_future_data_compare.xlsx"),
)
EVHOST_PREDICTION_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/all_future_predictions.csv")
)
EVHOST_SARS_PREDICTION_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/sars_cov_2_predictions.csv")
)
BINARY_RESULTS_PATH = os.environ.get(
    "EVHOST_ALL_FUTURE_BINARY_RESULTS",
    os.path.join(
        CONFIG["output_root"],
        "results_future_binary_fusion_unified_biomlp/all_future_predictions.csv",
    ),
)
OUTPUT_DIR = (
    os.path.join(
        CONFIG["output_root"],
        "compare_results/false_positive_analysis/novel_future_species_model_predictions_common",
    )
)
# Summary written by the earlier full-future revision of this analysis; used
# only for the optional original-vs-common comparison table.
LEGACY_SUMMARY_PATH = (
    os.path.join(
        CONFIG["data_root"],
        "compare_results/false_positive_analysis/novel_future_species_model_predictions"
        "/novel_future_model_prediction_summary.csv",
    )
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

# Score columns analysed in this script (EVHost PU first, matching the figure
# column order). The common-subset mask uses common_subset.MODEL_COLUMNS,
# which additionally contains "BioMLP_Binary" (EVHost BC) when the binary
# result table is available.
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
MODEL_PLOT_DISPLAY = dict(MODEL_DISPLAY)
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

# Curated novel-taxon set (2026-11 audit):
#  - Tusavirus 1: conspecific KX856940 'Tusavirus sp.' present in past set
#  - Rocahepevirus sp.: OP610066 is human HEV-C (R. ratti); 25 R. ratti in past
#  - Human lung cancer-associated polyomavirus: 99.73% identical to TSPyV
#    (Alphapolyomavirus octihominis, 23 records in past)
#  - Human astrovirus MLB3: genotype of a species present in past (MLB2)
#  - Betapolyomavirus sp.: genus-level label, novelty untestable
#  - Human circovirus 1 / Human hepatitis circovirus: same virus (HCirV-1)
CURATED_DROP_GROUPS = {
    "Tusavirus 1",
    "Human astrovirus MLB3",
    "Human lung cancer-associated polyomavirus",
    "Rocahepevirus sp.",
    "Betapolyomavirus sp.",
}
HCIRV_GROUPS = {"Human circovirus 1", "Human hepatitis circovirus"}
HCIRV_MERGED_NAME = "Human circovirus 1 (HCirV-1)"

# Display names for figure row labels (internal group name -> label).
DISPLAY_NAME_MAP = {
    "Anellovirus CY subtype": "Anellovirus CY",
    "Human circovirus 1 (HCirV-1)": "Human circovirus 1",
}

# Columns compared in the optional legacy-vs-common table.
LEGACY_COMPARISON_COLUMNS = [
    "model",
    "n_novel_future_samples",
    "n_positive_evaluable",
    "positive_label_predicted_positive",
    "recall_on_positive_labels",
    "n_predicted_positive",
    "positive_label_predicted_negative",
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


# Build ID/base_id -> Species lookup step used by this workflow.
def metadata_species_map() -> tuple[pd.DataFrame, dict]:
    """Return the metadata frame and an accession -> Species lookup map.

    Species names are taken exactly as in the earlier revision of this script
    (table 2 as source 'main', table 4 as source 'sars'), so species/group
    names stay comparable across revisions. When an accession appears more
    than once, the first occurrence wins.
    """
    meta_df = load_original_metadata()
    id_to_species: dict = {}
    for _, row in meta_df.iterrows():
        species = row.get("Species")
        if not isinstance(species, str) or not species or species == "nan":
            continue
        for key in (row.get("ID"), row.get("base_id")):
            if isinstance(key, str) and key and key != "nan":
                id_to_species.setdefault(key, species)
    return meta_df, id_to_species


# Load prediction tables step used by this workflow.
def load_evhost_prediction_tables() -> pd.DataFrame:
    """Concatenate the EVHost (PU) future prediction tables (full candidate pool)."""
    parts = []
    for path in EVHOST_PREDICTION_PATHS:
        if os.path.exists(path):
            parts.append(pd.read_csv(path))
        else:
            print(f"  WARNING: EVHost prediction file not found: {path}")
    if not parts:
        raise FileNotFoundError(
            "No EVHost prediction tables could be loaded from: "
            + ", ".join(EVHOST_PREDICTION_PATHS)
        )
    return pd.concat(parts, ignore_index=True, sort=False)


# Build common comparable subset step used by this workflow.
def build_common_subset_frame() -> tuple[pd.DataFrame, dict]:
    """Build the common comparable subset with ``evhost.common_subset``.

    The frame is anchored on the EVHost (PU) future predictions; baseline
    scores are attached from the comparison workbook. Rows where the label or
    any mask model column is missing are dropped. With the binary result
    table available the mask covers all ``common_subset.MODEL_COLUMNS`` (eight
    score columns); otherwise it falls back to the seven analysed columns and
    ``BioMLP_Binary`` stays all-NaN.
    """
    if not os.path.exists(EXCEL_PATH):
        raise FileNotFoundError(
            f"Comparison workbook not found: {EXCEL_PATH}. "
            "See the 'External analysis data' section of data/README.md."
        )

    our_df = load_evhost_prediction_tables()
    binary_df = None
    if os.path.exists(BINARY_RESULTS_PATH):
        binary_df = pd.read_csv(BINARY_RESULTS_PATH)
    else:
        print(
            "  WARNING: EVHost (BC) result table not found "
            f"({BINARY_RESULTS_PATH}); the common mask falls back to the "
            "seven analysed score columns."
        )
    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0)

    frame = common_subset.build_common_subset(
        our_df=our_df,
        excel_df=excel_df,
        binary_df=binary_df,
        id_column="ID",
    )
    mask_columns = [
        col
        for col in common_subset.MODEL_COLUMNS
        if binary_df is not None or col != "BioMLP_Binary"
    ]
    keep = common_subset.common_mask(frame, mask_columns)
    common = frame.loc[keep].reset_index(drop=True)

    anchor_ids = our_df["ID"].astype(str).str.strip()
    stats = {
        "anchor_rows": int(len(our_df)),
        "unique_anchor_ids": int(anchor_ids.nunique()),
        "duplicate_anchor_rows": int(len(our_df) - anchor_ids.nunique()),
        "excel_rows": int(len(excel_df)),
        "binary_rows": int(len(binary_df)) if binary_df is not None else 0,
        "mask_columns": mask_columns,
        "common_rows": int(len(common)),
        "common_positives": int((pd.to_numeric(common["label"], errors="coerce") == 1).sum()),
    }
    return common, stats


# Build novel scored samples step used by this workflow.
def build_common_novel_scored_df() -> tuple[pd.DataFrame, dict]:
    """Annotate the common subset with metadata species and select novel groups.

    Species annotation follows the earlier revision (ID first, then base_id);
    a species group is novel when its name never occurs in the past split of
    the metadata and at least one of its rows has label == 1.
    """
    meta_df, id_to_species = metadata_species_map()
    common, subset_stats = build_common_subset_frame()

    df = common.copy()
    df["ID"] = df["virus_ID"].astype(str).str.strip()
    df["base_id"] = df["ID"].str.split(".").str[0]

    df["Species"] = df["ID"].map(id_to_species)
    df.loc[df["Species"].isna(), "Species"] = (
        df.loc[df["Species"].isna(), "base_id"].map(id_to_species)
    )
    df["Species"] = df["Species"].astype(str).str.strip()
    df.loc[df["Species"].isin(["", "nan", "None"]), "Species"] = np.nan
    df["Species_group"] = df["Species"].map(
        lambda value: derive_species_group(value) if isinstance(value, str) else ""
    )
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["dataset_split"] = "future"

    for col in MODEL_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # Novelty: the species group never occurs in the past split.
    past = meta_df[meta_df["dataset_split"] == "past"].copy()
    if "Species_group" not in past.columns:
        past["Species_group"] = past["Species"].map(derive_species_group)
    past_groups = set(past["Species_group"].astype(str).str.strip())

    df["_is_novel"] = ~df["Species_group"].astype(str).str.strip().isin(past_groups)

    novel_df = df[df["_is_novel"] & df["Species"].notna()].copy()

    # Every kept novel species group needs at least one label=1 sample.
    group_positives = novel_df.groupby("Species_group")["label"].apply(
        lambda values: int((values == 1).sum())
    )
    keep_groups = set(group_positives[group_positives > 0].index)
    novel_df = novel_df[novel_df["Species_group"].isin(keep_groups)].copy()

    front = [
        "ID",
        "base_id",
        "Species",
        "Species_group",
        "Family",
        "Genus",
        "label",
        "dataset_split",
    ] + MODEL_COLUMNS
    scored = novel_df[[col for col in front if col in novel_df.columns]].reset_index(drop=True)

    diag = {
        "subset_stats": subset_stats,
        "common_rows": int(len(common)),
        "species_annotated": int(df["Species"].notna().sum()),
        "novel_rows_before_positive_filter": int((df["_is_novel"] & df["Species"].notna()).sum()),
        "novel_species_groups_all": int(
            df.loc[df["_is_novel"] & df["Species"].notna(), "Species_group"].nunique()
        ),
        "novel_species_groups_with_positive": len(keep_groups),
        "scored_rows": int(len(scored)),
        "scored_positive": int((scored["label"] == 1).sum()),
    }
    return scored, diag


# Curate novel groups step used by this workflow.
def curate_novel_groups(scored: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Drop audited false-novel groups and merge the two HCirV-1 names."""
    out = scored.copy()
    log = []
    drop_mask = out["Species_group"].isin(CURATED_DROP_GROUPS)
    for group in sorted(CURATED_DROP_GROUPS):
        n = int((out["Species_group"] == group).sum())
        log.append("dropped %s: %d rows" % (group, n))
    out = out[~drop_mask].copy()
    merge_mask = out["Species_group"].isin(HCIRV_GROUPS)
    n_merge = int(merge_mask.sum())
    out.loc[merge_mask, "Species_group"] = HCIRV_MERGED_NAME
    out.loc[merge_mask, "Species"] = HCIRV_MERGED_NAME
    log.append("merged two HCirV-1 names: %d rows" % n_merge)
    positives = int((pd.to_numeric(out["label"], errors="coerce") == 1).sum())
    log.append(
        "curated rows: %d; positives: %d; groups: %d"
        % (len(out), positives, out["Species_group"].nunique())
    )
    return out, log


# Model decision threshold step used by this workflow.
def get_model_threshold(model_column: str) -> float:
    """Decision threshold applied to one model column.

    Reconstruction for this port: every analysed column uses the uniform
    0.5 threshold, consistent with :func:`summarize_by_model`. The cluster
    original allowed per-model overrides; none were required here.
    """
    return THRESHOLD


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


# Summarize by species and model step used by this workflow.
def summarize_by_species_and_model(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Per-species-group prediction counts for every model.

    Reconstruction for this port (the cluster original was not distributed):
    the call signature and output file name follow the reference script; the
    column layout below is this repository's reconstruction of the counts.
    """
    rows = []
    group_col = "Species_group" if "Species_group" in scored_df.columns else "Species"
    species_order = (
        scored_df.groupby(group_col, dropna=False)
        .size()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )

    for species in species_order:
        group = scored_df[scored_df[group_col].astype(str) == species]
        label = pd.to_numeric(group["label"], errors="coerce")
        label_positive = label == 1
        label_negative = label == 0

        for model_col in MODEL_COLUMNS:
            if model_col not in scored_df.columns:
                continue
            score = pd.to_numeric(group[model_col], errors="coerce")
            valid = score.notna()
            pred_positive = valid & (score >= get_model_threshold(model_col))
            rows.append(
                {
                    "Species": species,
                    "model": MODEL_DISPLAY.get(model_col, model_col),
                    "model_column": model_col,
                    "threshold": get_model_threshold(model_col),
                    "n_future_samples": int(len(group)),
                    "n_label_positive": int(label_positive.sum()),
                    "n_label_negative": int(label_negative.sum()),
                    "n_label_missing": int(label.isna().sum()),
                    "n_scored": int(valid.sum()),
                    "n_missing_score": int((~valid).sum()),
                    "n_predicted_positive": int(pred_positive.sum()),
                    "n_positive_correct": int((label_positive & pred_positive).sum()),
                    "n_positive_missed": int((label_positive & valid & ~pred_positive).sum()),
                    "n_negative_correct": int((label_negative & valid & ~pred_positive).sum()),
                    "n_negative_false_positive": int((label_negative & pred_positive).sum()),
                }
            )

    return pd.DataFrame(rows)


# Correct prediction heatmap data step used by this workflow.
def build_species_correct_prediction_heatmap_df(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Per-species correct-prediction rates for every model.

    Reconstruction for this port (the cluster original was not distributed):
    "correct" means the thresholded prediction matches the dataset label on
    the rows where both the label and the model score are present.
    """
    rows = []
    group_col = "Species_group" if "Species_group" in scored_df.columns else "Species"
    species_order = (
        scored_df.groupby(group_col, dropna=False)
        .size()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )

    for species in species_order:
        group = scored_df[scored_df[group_col].astype(str) == species]
        label = pd.to_numeric(group["label"], errors="coerce")

        for model_col in MODEL_COLUMNS:
            if model_col not in scored_df.columns:
                continue
            score = pd.to_numeric(group[model_col], errors="coerce")
            evaluable = label.notna() & score.notna()
            threshold = get_model_threshold(model_col)
            correct = evaluable & ((score >= threshold) == (label == 1))
            positive = evaluable & (label == 1)
            negative = evaluable & (label == 0)
            n_evaluable = int(evaluable.sum())
            n_correct = int(correct.sum())
            n_positive = int(positive.sum())
            n_positive_correct = int((positive & correct).sum())
            n_negative = int(negative.sum())
            n_negative_correct = int((negative & correct).sum())
            rows.append(
                {
                    "Species": species,
                    "n_future_samples": int(len(group)),
                    "model": MODEL_DISPLAY.get(model_col, model_col),
                    "model_column": model_col,
                    "threshold": threshold,
                    "n_evaluable": n_evaluable,
                    "n_correct": n_correct,
                    "correct_rate": float(n_correct / n_evaluable) if n_evaluable else np.nan,
                    "n_positive_evaluable": n_positive,
                    "n_positive_correct": n_positive_correct,
                    "positive_correct_rate": (
                        float(n_positive_correct / n_positive) if n_positive else np.nan
                    ),
                    "n_negative_evaluable": n_negative,
                    "n_negative_correct": n_negative_correct,
                    "negative_correct_rate": (
                        float(n_negative_correct / n_negative) if n_negative else np.nan
                    ),
                    "correct_label": f"{n_correct}/{n_evaluable}" if n_evaluable else "",
                }
            )

    return pd.DataFrame(rows)


# Recognition heatmap data step used by this workflow.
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
            rows.append(
                {
                    "Species": species,
                    "n_original_species": (
                        int(group["Species"].astype(str).nunique())
                        if "Species" in group.columns
                        else 1
                    ),
                    "original_species": (
                        "; ".join(sorted(group["Species"].astype(str).unique()))
                        if "Species" in group.columns
                        else species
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
                        if n_positive_evaluable > 0
                        else np.nan
                    ),
                    "recognized": (
                        int(n_recognized_samples > 0) if n_positive_evaluable > 0 else np.nan
                    ),
                    "recognition_label": (
                        f"{n_recognized_samples}/{n_positive_evaluable}"
                        if n_positive_evaluable > 0
                        else ""
                    ),
                }
            )

    return pd.DataFrame(rows)


# Plot model recall summary step used by this workflow.
def plot_model_recall_summary(
    model_summary: pd.DataFrame,
    output_path: str,
) -> None:
    """Bar chart of recall on positive labels per model.

    Reconstruction for this port (the cluster original was not distributed).
    """
    data = model_summary[
        ["model", "positive_label_predicted_positive", "n_positive_evaluable", "recall_on_positive_labels"]
    ].copy()
    data = data.sort_values("recall_on_positive_labels", ascending=False)
    labels = data["model"].astype(str).tolist()
    recalls = pd.to_numeric(data["recall_on_positive_labels"], errors="coerce").to_numpy(dtype=float)
    if len(labels) == 0:
        return

    fig_width_cm = max(8.9, 3.0 + 1.1 * len(labels))
    fig, ax = plt.subplots(
        figsize=figure_size_from_cm(fig_width_cm, 5.4),
        facecolor="white",
    )
    positions = np.arange(len(labels))
    bars = ax.bar(
        positions,
        np.nan_to_num(recalls, nan=0.0),
        width=0.62,
        color=BAR_BLUE,
        edgecolor="none",
    )
    for position, bar, recall in zip(positions, bars, recalls):
        hit = int(data["positive_label_predicted_positive"].iloc[position])
        total = int(data["n_positive_evaluable"].iloc[position])
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(float(recall) if np.isfinite(recall) else 0.0, 1.0) + 0.03,
            f"{hit}/{total}",
            ha="center",
            va="bottom",
            fontsize=6,
            color=TEXT_COLOR,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=42, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall on positive labels")
    ax.set_title("Novel future species recall per model (common comparable subset)")
    fig.subplots_adjust(bottom=0.30)
    save_figure_with_pdf(fig, output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# Plot species correct prediction heatmap step used by this workflow.
def plot_species_correct_prediction_heatmap(
    heatmap_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Heatmap of per-species correct-prediction rates.

    Reconstruction for this port (the cluster original was not distributed):
    cell colours encode the overall correct rate and cell text shows
    "correct/evaluable" counts.
    """
    if len(heatmap_df) == 0:
        return

    species_order = heatmap_df["Species"].drop_duplicates().tolist()
    model_cols = [col for col in MODEL_COLUMNS if col in set(heatmap_df["model_column"])]
    rates = (
        heatmap_df.pivot(index="Species", columns="model_column", values="correct_rate")
        .reindex(index=species_order, columns=model_cols)
    )
    counts = (
        heatmap_df.pivot(index="Species", columns="model_column", values="correct_label")
        .reindex(index=species_order, columns=model_cols)
    )
    masked_values = np.ma.masked_invalid(rates.to_numpy(dtype=float))

    cmap = HEATMAP_CMAP.copy()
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

    for i in range(n_species):
        for j in range(n_models):
            label = counts.iloc[i, j]
            if isinstance(label, str) and label:
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=5,
                    color=TEXT_COLOR,
                )

    ax.set_xlim(0, n_models)
    ax.set_ylim(n_species, 0)
    ax.set_xticks(np.arange(n_models) + 0.5)
    ax.set_xticklabels(
        [MODEL_PLOT_DISPLAY.get(col, col) for col in model_cols],
        rotation=42,
        ha="right",
    )
    ax.set_yticks(np.arange(n_species) + 0.5)
    ax.set_yticklabels(species_order, fontsize=6, ha="right")
    for tick_label in ax.get_yticklabels():
        tick_label.set_clip_on(False)
    ax.tick_params(axis="both", length=0, colors=TEXT_COLOR)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.032, pad=0.025, ticks=[0, 0.5, 1])
    cbar.set_label("Correct-prediction rate", fontsize=7, color=TEXT_COLOR)
    cbar.ax.tick_params(labelsize=6, colors=TEXT_COLOR, length=2)
    cbar.outline.set_linewidth(0.45)

    ax.set_title(
        "Novel future species correct predictions per model (common comparable subset)",
        fontsize=7.5,
        pad=8,
    )
    fig.subplots_adjust(left=0.40, right=0.90, top=0.92, bottom=0.25)
    save_figure_with_pdf(fig, output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# Plot recognition probability heatmap step used by this workflow.
def plot_species_model_recognition_heatmap(
    recognition_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Probability colours, recognized-positive numerators, species (positive N).

    Preserve the input species order and original model order without alias
    aggregation. This helper depends only on the existing numerical summary.
    Opaque RGB rectangles and a vector colorbar avoid indexed raster images
    during Illustrator import; every label remains editable Arial text.
    """
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextToPath

    model_names = {
        "BioMLP_Fusion": "EVHost", "dnabert": "BERT-infect DNABERT",
        "vibe": "BERT-infect VIBE", "deepac": "DeePac_vir",
        "zoonotic_rank": "zoonotic rank", "blast": "BLAST", "kNN": "kNN",
    }
    required = ["Species", "model", "model_column", "n_positive_evaluable",
                "n_recognized_positive_samples", "mean_prediction_probability"]
    heat = recognition_df[required].copy()
    if heat.empty or heat[required].isna().any().any():
        raise ValueError("Empty or missing recognition summary values")
    species = heat.Species.drop_duplicates().tolist()
    models = list(model_names)
    if set(heat.model_column) != set(models):
        raise ValueError("Unexpected model columns")
    if not heat.model.eq(heat.model_column.map(model_names)).all():
        raise ValueError("Unexpected model display names")
    if heat.duplicated(["Species", "model_column"]).any() or len(heat) != len(species) * len(models):
        raise ValueError("Recognition summary must be a complete unique grid")
    for col in ["n_positive_evaluable", "n_recognized_positive_samples"]:
        values = pd.to_numeric(heat[col], errors="raise")
        if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f"Invalid nonnegative integer count: {col}")
        heat[col] = values.astype(int)
    if (heat.n_positive_evaluable <= 0).any() or (heat.n_recognized_positive_samples > heat.n_positive_evaluable).any():
        raise ValueError("Invalid recognized-positive numerator/denominator")
    if heat.groupby("Species").n_positive_evaluable.nunique().ne(1).any():
        raise ValueError("Model denominators disagree; a common row N is invalid")
    heat["mean_prediction_probability"] = pd.to_numeric(heat.mean_prediction_probability, errors="raise")
    if not np.isfinite(heat.mean_prediction_probability).all() or not heat.mean_prediction_probability.between(0, 1).all():
        raise ValueError("Prediction probabilities must be finite and between 0 and 1")

    probabilities = heat.pivot(index="Species", columns="model_column", values="mean_prediction_probability").loc[species, models]
    counts = heat.pivot(index="Species", columns="model_column", values="n_recognized_positive_samples").loc[species, models]
    totals = heat.groupby("Species", sort=False).n_positive_evaluable.first()
    row_labels = [f"{DISPLAY_NAME_MAP.get(s, s)} ({int(totals[s])})" for s in species]
    font_path = findfont(FontProperties(family="Arial"), fallback_to_default=False)
    font = FontProperties(fname=font_path, size=7)
    subfont = FontProperties(fname=font_path, size=5)
    text_path = TextToPath()
    pt_mm = 25.4 / 72
    angle = np.deg2rad(55)

    def display_parts(model):
        label = model_names[model]
        return ("BERT-infect", label.split()[-1]) if model in ("dnabert", "vibe") else (label, "")

    def width(text, prop):
        return text_path.get_text_width_height_descent(text, prop, False)[0]

    def parts_width(parts):
        return width(parts[0], font) + (0.5 + width(parts[1], subfont) if parts[1] else 0)

    left_mm = 1.5 + max(width(t, font) for t in row_labels) * pt_mm + 5 * pt_mm
    bottom_mm = 3.5 + max(parts_width(display_parts(m)) for m in models) * np.sin(angle) * pt_mm
    top_mm = 7.0
    right_mm = 2.0 + 2.5 + 2 * pt_mm + width("1", font) * pt_mm + 5 * pt_mm + 7 * pt_mm + 1.0
    plot_w_mm = 42.0
    plot_h_mm = 44.0
    fig_w_mm = left_mm + plot_w_mm + right_mm
    fig_h_mm = bottom_mm + plot_h_mm + top_mm
    # Keep the original probability colormap; recognition_rate is never used.
    cmap = LinearSegmentedColormap.from_list("prediction_probability",
        ["#cfd8df", "#a9c6dc", "#6faad0", "#2b7fb8", "#083f75"])
    norm = Normalize(vmin=0, vmax=1)
    rc = {"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42,
          "ps.fonttype": 42, "svg.fonttype": "none", "text.usetex": False,
          "savefig.bbox": None, "savefig.transparent": False, "axes.linewidth": 0.5}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(fig_w_mm / 25.4, fig_h_mm / 25.4), facecolor="white")
        ax = fig.add_axes([left_mm / fig_w_mm, bottom_mm / fig_h_mm,
                           plot_w_mm / fig_w_mm, plot_h_mm / fig_h_mm])
        for i in range(len(species)):
            for j in range(len(models)):
                rgb = cmap(norm(float(probabilities.iloc[i, j])))[:3]
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                    facecolor=rgb, edgecolor="none", linewidth=0, antialiased=False,
                    alpha=1.0, rasterized=False, zorder=0))
                linear = np.where(np.array(rgb) <= 0.04045, np.array(rgb) / 12.92,
                                  ((np.array(rgb) + 0.055) / 1.055) ** 2.4)
                luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
                count = int(counts.iloc[i, j])
                color = "white" if count > 0 and (1.05 / (luminance + 0.05)) > ((luminance + 0.05) / 0.05) else "black"
                ax.text(j, i, str(count), ha="center", va="center", fontproperties=font, color=color)
        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_ylim(len(species) - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks(np.arange(len(species)))
        ax.set_yticklabels(row_labels, fontproperties=font)
        ax.tick_params(axis="y", length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([(left_mm + plot_w_mm + 2) / fig_w_mm,
                           bottom_mm / fig_h_mm, 2.5 / fig_w_mm, plot_h_mm / fig_h_mm])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 1])
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        cb.ax.set_yticklabels(["0", "1"], fontproperties=font)
        cb.ax.tick_params(length=0, pad=2)
        cb.outline.set_linewidth(0.45)
        cb.set_label("Prediction probability", fontproperties=font, labelpad=5)
        anchor_y_mm = bottom_mm - 1.8
        for j, model in enumerate(models):
            parts = display_parts(model)
            sub_width = width(parts[1], subfont) if parts[1] else 0
            anchor_x_mm = left_mm + (j + 0.5) * plot_w_mm / len(models)
            for text, x_pt, y_pt, prop in [
                (parts[0], -parts_width(parts), 0, font),
                (parts[1], -sub_width, -1.8, subfont)]:
                if text:
                    dx_mm = (x_pt * np.cos(angle) - y_pt * np.sin(angle)) * pt_mm
                    dy_mm = (x_pt * np.sin(angle) + y_pt * np.cos(angle)) * pt_mm
                    fig.text((anchor_x_mm + dx_mm) / fig_w_mm,
                             (anchor_y_mm + dy_mm) / fig_h_mm, text,
                             fontproperties=prop, rotation=55, rotation_mode="anchor",
                             ha="left", va="baseline")
        fig.text(0.5, 1 - 1.5 / fig_h_mm,
                 "Future-only human-positive species/groups recognized by each model",
                 ha="center", va="top", fontproperties=font)
        fig.canvas.draw()
        stem = os.path.splitext(output_path)[0]
        fig.savefig(stem + ".png", dpi=600, facecolor="white")
        fig.savefig(stem + ".pdf", facecolor="white")
        fig.savefig(stem + ".svg", facecolor="white")
        plt.close(fig)
    print("Recognition heatmap layout: " + json.dumps({
        "species": len(species), "models": len(models), "cells": len(heat),
        "figure_mm": [fig_w_mm, fig_h_mm], "left_mm": left_mm,
        "bottom_mm": bottom_mm, "plot_mm": [plot_w_mm, plot_h_mm],
        "font": font_path, "body_pt": 7, "subscript_pt": 5,
        "row_labels": row_labels, "models_order": models,
        "numerator_totals": counts.sum().to_dict()}, ensure_ascii=False))


# Redraw heatmap only step used by this workflow.
def plot_only(summary_path: str | None = None) -> pd.DataFrame:
    """Read the existing summary only; do not rebuild any analysis table."""
    import hashlib
    path = summary_path or os.path.join(
        OUTPUT_DIR, "novel_future_species_model_recognition_heatmap_summary_common.csv"
    )
    with open(path, "rb") as handle:
        before = hashlib.sha256(handle.read()).hexdigest()
    recognition_df = pd.read_csv(path)
    plot_species_model_recognition_heatmap(
        recognition_df,
        os.path.join(
            os.path.dirname(os.path.abspath(path)),
            "novel_future_species_model_recognition_heatmap_common.png",
        ),
    )
    with open(path, "rb") as handle:
        after = hashlib.sha256(handle.read()).hexdigest()
    if before != after:
        raise RuntimeError("Recognition summary changed while plotting")
    print(f"Plot-only complete; unchanged summary SHA256={after}")
    return recognition_df


# Compare with legacy summary step used by this workflow.
def compare_with_legacy_summary(model_summary: pd.DataFrame) -> pd.DataFrame | None:
    """Merge the legacy full-future summary with the common-subset summary."""
    if not os.path.exists(LEGACY_SUMMARY_PATH):
        print(f"  Legacy summary not found; comparison skipped: {LEGACY_SUMMARY_PATH}")
        return None
    old = pd.read_csv(LEGACY_SUMMARY_PATH)[LEGACY_COMPARISON_COLUMNS].copy()
    new = model_summary[LEGACY_COMPARISON_COLUMNS].copy()
    comparison = old.merge(new, on="model", how="outer", suffixes=("_original", "_common"))
    comparison_path = os.path.join(OUTPUT_DIR, "novel_future_original_vs_common.csv")
    comparison.to_csv(comparison_path, index=False)
    print(f"  Saved: {comparison_path}")
    print()
    print("=" * 78)
    print("legacy full-future scope  vs  common comparable subset")
    print("=" * 78)
    print(comparison.to_string(index=False))
    return comparison


# Per-model positive species table step used by this workflow.
def build_per_model_positive_species_table(
    scored_df: pd.DataFrame,
    model_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """Count recognized positive sequences and covered species per model."""
    positive_total = int((scored_df["label"] == 1).sum())
    n_species = int(scored_df.loc[scored_df["label"] == 1, "Species_group"].nunique())
    rows = []
    for _, summary_row in model_summary.iterrows():
        model_column = summary_row["model_column"]
        score = pd.to_numeric(scored_df[model_column], errors="coerce")
        hit = (scored_df["label"] == 1) & (score >= get_model_threshold(model_column))
        hit_species = scored_df.loc[hit, "Species_group"].nunique()
        rows.append(
            {
                "model": summary_row["model"],
                "positive_sequences_recognised": int(hit.sum()),
                "species_covered": int(hit_species),
                "recall": float(hit.sum() / positive_total) if positive_total else np.nan,
            }
        )
    table = pd.DataFrame(rows).sort_values(
        "positive_sequences_recognised", ascending=False
    )
    return table, positive_total, n_species


# Run the script workflow from data loading through output generation.
def main() -> None:
    print("=" * 78)
    print("Novel Future Species Model Predictions on the COMMON comparable subset")
    print("=" * 78)
    ensure_dir(OUTPUT_DIR)

    scored_df, diag = build_common_novel_scored_df()

    scored_df, curation_log = curate_novel_groups(scored_df)
    print()
    print("[0/4] manual curation of novel groups:")
    for line in curation_log:
        print("  " + line)

    stats = diag["subset_stats"]
    print(f"\n[1/4] common comparable subset: {diag['common_rows']} rows "
          f"(anchor rows={stats.get('anchor_rows')}, "
          f"duplicate anchor rows={stats.get('duplicate_anchor_rows')})")
    print(f"      mask columns     : {len(stats.get('mask_columns', []))} score columns "
          f"({stats.get('common_positives')} positives in the subset)")
    print(f"      species annotated : {diag['species_annotated']}/{diag['common_rows']}")
    print(f"      novel rows (any)  : {diag['novel_rows_before_positive_filter']} "
          f"in {diag['novel_species_groups_all']} species groups")
    print(f"      novel w/ >=1 pos. : {diag['novel_species_groups_with_positive']} groups")
    print(f"      scored samples    : {diag['scored_rows']}  positive={diag['scored_positive']}")

    print("\n  per-species composition:")
    composition = (
        scored_df.groupby("Species_group")
        .agg(n=("label", "size"), pos=("label", lambda values: int((values == 1).sum())))
        .sort_values(["pos", "n"], ascending=False)
    )
    print(composition.to_string())

    sample_path = os.path.join(OUTPUT_DIR, "novel_future_samples_common.csv")
    scored_df.to_csv(sample_path, index=False)
    print(f"\n  Saved: {sample_path}")

    # ---- Reuse the summarizers of the earlier revision ----
    print("\n[2/4] summarizing (reusing the original summarizers)...")
    model_summary = summarize_by_model(scored_df)
    model_summary_path = os.path.join(OUTPUT_DIR, "novel_future_model_prediction_summary_common.csv")
    model_summary.to_csv(model_summary_path, index=False)
    print(f"  Saved: {model_summary_path}")

    species_model_summary = summarize_by_species_and_model(scored_df)
    species_model_path = os.path.join(OUTPUT_DIR, "novel_future_species_model_prediction_counts_common.csv")
    species_model_summary.to_csv(species_model_path, index=False)
    print(f"  Saved: {species_model_path}")

    heatmap_df = build_species_correct_prediction_heatmap_df(scored_df)
    heatmap_summary_path = os.path.join(
        OUTPUT_DIR, "novel_future_species_correct_prediction_heatmap_summary_common.csv"
    )
    heatmap_df.to_csv(heatmap_summary_path, index=False)
    print(f"  Saved: {heatmap_summary_path}")

    recognition_df = build_species_model_recognition_heatmap_df(scored_df)
    recognition_summary_path = os.path.join(
        OUTPUT_DIR, "novel_future_species_model_recognition_heatmap_summary_common.csv"
    )
    recognition_df.to_csv(recognition_summary_path, index=False)
    print(f"  Saved: {recognition_summary_path}")

    print("\n[3/4] plots ...")
    recall_plot_path = os.path.join(OUTPUT_DIR, "novel_future_model_recall_common.png")
    plot_model_recall_summary(model_summary, recall_plot_path)
    print(f"  Saved: {recall_plot_path}")

    recognition_plot_path = os.path.join(
        OUTPUT_DIR, "novel_future_species_model_recognition_heatmap_common.png"
    )
    plot_species_model_recognition_heatmap(recognition_df, recognition_plot_path)
    print(f"  Saved: {recognition_plot_path}")

    try:
        correct_plot_path = os.path.join(
            OUTPUT_DIR, "novel_future_species_correct_prediction_heatmap_common.png"
        )
        plot_species_correct_prediction_heatmap(heatmap_df, correct_plot_path)
        print(f"  Saved: {correct_plot_path}")
    except Exception as exc:  # best-effort figure; never blocks the main results
        print(f"  [WARN] correct-prediction heatmap skipped: {exc}")

    # ---- Compare against the legacy full-future summary ----
    print("\n[4/4] original vs common ...")
    compare_with_legacy_summary(model_summary)

    # ---- Per-model species-level hits (the manuscript numbers) ----
    print()
    print("=" * 78)
    print("per-model: positive sequences recognised, and species covered")
    print("=" * 78)
    per_model_table, positive_total, n_species = build_per_model_positive_species_table(
        scored_df, model_summary
    )
    print(f"  test set: {len(scored_df)} samples, {positive_total} positives, {n_species} species")
    print(per_model_table.to_string(index=False))
    per_model_path = os.path.join(OUTPUT_DIR, "novel_future_per_model_positive_species_common.csv")
    per_model_table.to_csv(per_model_path, index=False)
    print(f"\n  Saved: {per_model_path}")

    print()
    print("Saved under:")
    print(f"  {OUTPUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Novel future species model predictions on the common comparable subset"
        )
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw only the recognition probability heatmap from an existing summary CSV",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Recognition summary CSV for --plot-only (default: OUTPUT_DIR copy)",
    )
    args = parser.parse_args()
    if args.plot_only:
        plot_only(args.summary)
    else:
        main()
