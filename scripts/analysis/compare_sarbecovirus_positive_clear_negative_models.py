# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare sarbecovirus positives against clearly non-human future negatives.

This script builds a new evaluation set:
  1. Positive samples: label=1 samples from the sarbecovirus/CoV2 comparison
     data already used by compare_cov2_models.py.
  2. Negative samples: 100 random future sequences from 000_supplementary_table_2.txt
     whose species never has a human label in either past or future metadata,
     and are found in VHDB without any human host signal.

The selected test set is saved, then evaluated with the same plotting and
metric functions used by compare_cov2_models.py.
"""

import os
import sys
from typing import Iterable, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox, offset_copy
import numpy as np
import pandas as pd
from scipy import stats

# Keep all text editable in vector output and use the selected Python backend
# for both rendering and visual QA.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'

EVALUATE_MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "evaluate_model"))
if EVALUATE_MODEL_DIR not in sys.path:
    sys.path.append(EVALUATE_MODEL_DIR)

from find_mislabeled_negatives import load_vhdb, lookup_host

import compare_cov2_models as cov2

# Keep model names editable in vector output while preserving the typographic
# hierarchy used by the reference figure.  The shared module already provides
# the DNABERT/VIBE lower-right suffix mapping; add the underscore-based DeePac
# label to the same mapping for the unchanged shared plots.
cov2.SUBSCRIPT_LABELS.update({
    'DeePac_vir': ('DeePac', 'vir'),
})

# The shared plotting module resets matplotlib defaults on import. Reapply the
# vector-export settings after that import so SVG text remains editable.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42


# ================= Configuration =================
COV2_EXCEL_PATH = cov2.EXCEL_PATH
SARBECO_PU_RESULTS_PATH = cov2.OUR_RESULTS_PATH
SARS_META_PATH = cov2.SARS_META_PATH

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", os.path.join(REPO_ROOT, "data")),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", os.path.join(REPO_ROOT, "outputs")),
}
DATA_DIR = CONFIG["data_root"]
# The released result table is bundled; the reference inputs follow the
# EVHOST_DATA_ROOT layout documented in data/README.md.
ALL_FUTURE_PU_RESULTS_PATH = os.path.join(DATA_DIR, "all_future_predictions.csv")
ALL_FUTURE_EXCEL_PATH = os.path.join(DATA_DIR, "bert_infect_dataset/all_future_data_compare.xlsx")
METADATA_PATH = os.path.join(DATA_DIR, "bert_infect_dataset/000_supplementary_table_2.txt")
VHDB_TSV = os.path.join(DATA_DIR, "external/vhdb/virushostdb.tsv")
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "sarbecovirus_positive_clear_negative_comparison")

NEGATIVE_SAMPLE_SIZE = 100
RANDOM_SEED = 123
PAST_YEAR_END = 2017
HUMAN_TERMS = ("human", "homo sapiens")
# Target journal layout: all exported panels are designed at a 60 mm overall
# width.  Height remains plot-specific so labels and legends stay readable.
PLOT_WIDTH_CM = 6.0
# Box-plot typography is specified independently of the shared comparison
# plots so this targeted revision does not change their appearance.
BOXPLOT_FONT_SIZE = 7.0
BOXPLOT_SUBSCRIPT_FONT_SIZE = 5.0
BOXPLOT_LABEL_ROTATION = 55
BOXPLOT_LABEL_Y = -0.18
BOXPLOT_BOTTOM_MARGIN = 0.30

MODEL_COLUMNS = [
    "dnabert",
    "vibe",
    "deepac",
    "zoonotic_rank",
    "blast",
    "kNN",
    "BioMLP_Fusion",
]


def configure_fixed_plot_width() -> None:
    """Make every reused cov2 plotting function use a 60 mm canvas width.

    The shared module selects widths independently for each plot.  Replacing
    only its size-conversion helpers at runtime keeps all plotting/data logic
    unchanged while applying one explicit width to metrics, ROC, PR,
    probability, score-gap, and calibration outputs.
    """

    def fixed_scaled_size(_width_cm, height_cm):
        # ``figure_size_from_cm`` normally applies a 0.80 scale factor.  Do
        # not apply it to the width here: the requested exported width is
        # 60 mm, not 48 mm.  Keep the historical height scaling for plots that
        # use this helper so their aspect remains compact.
        return cov2.cm_to_inches(PLOT_WIDTH_CM), cov2.cm_to_inches(height_cm) * cov2.FIGURE_SCALE

    def fixed_raw_size(_width_cm, height_cm):
        return cov2.cm_to_inches(PLOT_WIDTH_CM), cov2.cm_to_inches(height_cm)

    def fixed_save_plot_with_pdf(fig, output_path):
        """Save at the requested canvas size without tight-bbox rescaling.

        Matplotlib treats ``bbox_inches=None`` as "use the rcParam".  The
        shared plotting module sets that rcParam to ``'tight'``, so suspend it
        explicitly for this save operation and restore it afterwards.
        """
        previous_bbox = mpl.rcParams.get('savefig.bbox')
        try:
            mpl.rcParams['savefig.bbox'] = None
            fig.savefig(
                output_path,
                dpi=cov2.FIGURE_DPI,
                bbox_inches=None,
                pad_inches=0,
                facecolor='white',
            )
            print(f'  Saved: {output_path}')
            output_root, output_ext = os.path.splitext(output_path)
            if output_ext.lower() != '.pdf':
                pdf_output_path = f'{output_root}.pdf'
                fig.savefig(
                    pdf_output_path,
                    format='pdf',
                    bbox_inches=None,
                    pad_inches=0,
                    facecolor='white',
                )
                print(f'  Saved: {pdf_output_path}')
        finally:
            mpl.rcParams['savefig.bbox'] = previous_bbox

    original_metrics = cov2.plot_metrics_comparison
    original_roc = cov2.plot_roc_curves
    original_pr = cov2.plot_pr_curves
    original_calibration = cov2.plot_calibration_comparison
    original_score_gap = cov2.plot_score_gap_comparison

    def compact_score_gap(merged_df, model_columns, output_path):
        """Run the shared score-gap plot with 60 mm-safe title and margins."""
        original_set_title = Axes.set_title
        original_subplots_adjust = Figure.subplots_adjust
        original_apply_labels = cov2.apply_editable_xticklabels
        original_legend = Axes.legend

        def safe_set_title(ax, label, *args, **kwargs):
            if label == 'CoV2-related: Mean probability gap (human vs non-human)':
                label = 'CoV2-related: Mean probability gap\n(human vs non-human)'
            return original_set_title(ax, label, *args, **kwargs)

        def safe_subplots_adjust(fig, *args, **kwargs):
            if kwargs.get('left') == 0.11:
                kwargs = dict(kwargs)
                kwargs['left'] = 0.18
            if kwargs.get('bottom', 0) < 0.32:
                kwargs = dict(kwargs)
                kwargs['bottom'] = 0.32
            return original_subplots_adjust(fig, *args, **kwargs)

        def safe_apply_labels(ax, labels, *args, **kwargs):
            kwargs = dict(kwargs)
            kwargs['rotation'] = 75
            kwargs['y'] = -0.08
            if kwargs.get('ha') == 'right':
                kwargs['ha'] = 'center'
            return original_apply_labels(ax, labels, *args, **kwargs)

        def safe_legend(ax, *args, **kwargs):
            if kwargs.get('ncol') == 2:
                kwargs = dict(kwargs)
                kwargs['ncol'] = 1
            return original_legend(ax, *args, **kwargs)

        Axes.set_title = safe_set_title
        Figure.subplots_adjust = safe_subplots_adjust
        cov2.apply_editable_xticklabels = safe_apply_labels
        Axes.legend = safe_legend
        try:
            return original_score_gap(merged_df, model_columns, output_path)
        finally:
            Axes.set_title = original_set_title
            Figure.subplots_adjust = original_subplots_adjust
            cov2.apply_editable_xticklabels = original_apply_labels
            Axes.legend = original_legend

    cov2.figure_size_from_cm = fixed_scaled_size
    cov2.figure_size_from_cm_raw = fixed_raw_size
    cov2.save_plot_with_pdf = fixed_save_plot_with_pdf
    cov2.plot_score_gap_comparison = compact_score_gap

    # Keep long shared-plot titles inside the 60 mm canvas.  This wrapper is
    # limited to the auxiliary shared plots and restores Matplotlib methods
    # immediately after each call.
    title_replacements = {
        'CoV2-related: ROC curves comparison': 'ROC curves',
        'CoV2-related: Precision-recall curves comparison': 'Precision–recall curves',
        'CoV2-related: Calibration curves comparison': 'Calibration curves',
    }

    def compact_aux_plot(plot_func, *args, **kwargs):
        original_set_title = Axes.set_title
        original_set_xlim = Axes.set_xlim
        original_suptitle = plt.suptitle
        original_subplots_adjust = Figure.subplots_adjust
        original_apply_labels = cov2.apply_editable_xticklabels
        original_text = Axes.text

        def safe_set_title(ax, label, *a, **k):
            return original_set_title(ax, title_replacements.get(label, label), *a, **k)

        def safe_suptitle(*a, **k):
            if a and a[0] == 'CoV2-related: Model Performance Comparison':
                a = ('Model performance',) + tuple(a[1:])
            return original_suptitle(*a, **k)

        def safe_set_xlim(ax, left=None, right=None, *a, **k):
            # Metrics uses -0.48 as its default; add room for the first
            # rotated model label on the narrow 60 mm canvas.
            if left == -0.48:
                left = -0.90
            return original_set_xlim(ax, left, right, *a, **k)

        def safe_apply_labels(ax, labels, *a, **k):
            if plot_func is original_metrics:
                # Keep full model identities; use steeper centered labels to
                # fit the complete BERT-infect names on the narrow canvas.
                k = dict(k)
                k['rotation'] = 75
                k['y'] = -0.08
            if k.get('ha') == 'right':
                k = dict(k)
                k['ha'] = 'center'
            return original_apply_labels(ax, labels, *a, **k)

        def safe_text(ax, x, y, s=None, *a, **k):
            if plot_func is original_metrics and str(s) == '0.000':
                return None
            return original_text(ax, x, y, s, *a, **k)

        def safe_subplots_adjust(fig, *a, **k):
            if k.get('left', 0) < 0.15:
                k = dict(k)
                k['left'] = 0.18
            if plot_func is original_metrics and k.get('bottom', 0) < 0.32:
                k = dict(k)
                k['bottom'] = 0.32
            return original_subplots_adjust(fig, *a, **k)

        Axes.set_title = safe_set_title
        Axes.set_xlim = safe_set_xlim
        plt.suptitle = safe_suptitle
        Figure.subplots_adjust = safe_subplots_adjust
        cov2.apply_editable_xticklabels = safe_apply_labels
        Axes.text = safe_text
        try:
            return plot_func(*args, **kwargs)
        finally:
            Axes.set_title = original_set_title
            Axes.set_xlim = original_set_xlim
            plt.suptitle = original_suptitle
            Figure.subplots_adjust = original_subplots_adjust
            cov2.apply_editable_xticklabels = original_apply_labels
            Axes.text = original_text

    cov2.plot_metrics_comparison = lambda *a, **k: compact_aux_plot(original_metrics, *a, **k)
    cov2.plot_roc_curves = lambda *a, **k: compact_aux_plot(original_roc, *a, **k)
    cov2.plot_pr_curves = lambda *a, **k: compact_aux_plot(original_pr, *a, **k)
    cov2.plot_calibration_comparison = lambda *a, **k: compact_aux_plot(original_calibration, *a, **k)


def read_metadata(path: str) -> pd.DataFrame:
    print(f"\n[LOAD] Loading metadata: {path}")
    df = pd.read_csv(path, sep="\t", skiprows=4, encoding="latin-1", low_memory=False)
    if "Accession" in df.columns:
        df = df.rename(columns={"Accession": "ID"})
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    lower_to_col = {str(col).lower(): col for col in df.columns}
    for col in candidates:
        found = lower_to_col.get(col.lower())
        if found is not None:
            return found
    return None


def normalize_id_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip()


def base_id_series(values: pd.Series) -> pd.Series:
    return normalize_id_series(values).str.split(".").str[0].str.strip()


def text_has_human(value) -> bool:
    text = str(value).lower()
    return any(term in text for term in HUMAN_TERMS)


def derive_human_label(df: pd.DataFrame) -> pd.Series:
    label_col = first_existing_column(df, ["label", "host_label", "Host_label", "human_label"])
    if label_col is not None:
        labels = pd.to_numeric(df[label_col], errors="coerce")
        if labels.notna().any():
            out = pd.Series(np.nan, index=df.index, dtype=float)
            out[labels == 0] = 0.0
            out[labels == 1] = 1.0
            return out

    host_col = first_existing_column(df, ["Host", "host", "host_name", "Host_Name"])
    if host_col is not None:
        host_text = df[host_col].astype(str).str.strip()
        labels = host_text.apply(lambda value: int(text_has_human(value))).astype(float)
        labels[host_text.isin(["", "nan", "NaN", "-"])] = np.nan
        return labels

    raise ValueError("Cannot derive human/non-human labels from metadata.")


def future_mask_from_metadata(df: pd.DataFrame) -> pd.Series:
    dataset_col = first_existing_column(df, ["dataset", "split", "data_split", "set", "subset"])
    if dataset_col is not None:
        return df[dataset_col].astype(str).str.lower().str.contains("future", na=False)

    year_col = first_existing_column(df, ["collection_year", "year", "Year"])
    if year_col is not None:
        years = pd.to_numeric(df[year_col], errors="coerce")
        return years > PAST_YEAR_END

    print("  [WARNING] No dataset/year column found; treating all metadata rows as future candidates.")
    return pd.Series(True, index=df.index)


def id_sets_from_metadata(df: pd.DataFrame) -> Tuple[Set[str], Set[str]]:
    id_col = first_existing_column(df, ["ID", "Accession", "accession", "virus_ID", "refseq.id"])
    if id_col is None:
        raise ValueError("Cannot find an ID column in selected metadata.")
    ids = set(normalize_id_series(df[id_col]).dropna())
    base_ids = set(base_id_series(df[id_col]).dropna())
    ids.discard("")
    base_ids.discard("")
    ids.discard("nan")
    base_ids.discard("nan")
    return ids, base_ids


def row_matches_ids(df: pd.DataFrame, ids: Set[str], base_ids: Set[str]) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for col in ["virus_ID", "ID", "refseq.id", "Accession", "accession"]:
        if col in df.columns:
            values = normalize_id_series(df[col])
            mask = mask | values.isin(ids) | base_id_series(values).isin(base_ids)
    if "base_id" in df.columns:
        mask = mask | normalize_id_series(df["base_id"]).isin(base_ids)
    return mask


def build_clear_negative_candidates(metadata_df: pd.DataFrame, vhdb_indexes: Tuple) -> pd.DataFrame:
    species_col = first_existing_column(
        metadata_df,
        ["Species", "species", "Organism_Name", "organism_name", "name"],
    )
    if species_col is None:
        raise ValueError("Cannot find a species/name column in metadata.")

    df = metadata_df.copy()
    df["_species_norm"] = df[species_col].astype(str).str.strip()
    df["_human_label"] = derive_human_label(df)
    df["_is_future"] = future_mask_from_metadata(df)

    valid_species = df["_species_norm"].notna() & (df["_species_norm"] != "") & (df["_species_norm"].str.lower() != "nan")
    species_groups = df.loc[valid_species].groupby("_species_norm")["_human_label"]
    species_has_human = species_groups.max()
    species_has_unknown = species_groups.apply(lambda values: values.isna().any())
    clear_negative_species = set(
        species_has_human[(species_has_human == 0) & (~species_has_unknown)].index
    )

    metadata_candidates = df[
        df["_is_future"]
        & df["_species_norm"].isin(clear_negative_species)
        & (df["_human_label"] == 0)
    ].copy()

    db, norm_map, norm_by_key, first_index, token_index = vhdb_indexes
    vhdb_records = []
    vhdb_clear_negative_species = set()
    for species in sorted(metadata_candidates["_species_norm"].dropna().unique()):
        found, has_human, hosts, matched_name, match_reason = lookup_host(
            species, db, norm_map, norm_by_key, first_index, token_index
        )
        vhdb_records.append({
            "species": species,
            "found_in_vhdb": found,
            "has_human_host": has_human,
            "matched_name": matched_name,
            "match_reason": match_reason,
            "vhdb_hosts": "; ".join(sorted(hosts)) if hosts else "",
        })
        if found and not has_human:
            vhdb_clear_negative_species.add(species)

    vhdb_lookup_df = pd.DataFrame(vhdb_records)
    vhdb_lookup_path = os.path.join(OUTPUT_DIR, "metadata_clear_negative_vhdb_host_lookup.csv")
    vhdb_lookup_df.to_csv(vhdb_lookup_path, index=False)
    print(f"  Saved VHDB lookup details: {vhdb_lookup_path}")

    candidates = metadata_candidates[
        metadata_candidates["_species_norm"].isin(vhdb_clear_negative_species)
    ].copy()
    if not vhdb_lookup_df.empty:
        candidates = candidates.merge(
            vhdb_lookup_df,
            left_on="_species_norm",
            right_on="species",
            how="left",
        )

    id_col = first_existing_column(candidates, ["ID", "Accession", "accession", "virus_ID", "refseq.id"])
    if id_col is not None:
        candidates["_base_id"] = base_id_series(candidates[id_col])
        candidates = candidates.drop_duplicates("_base_id", keep="first")

    print("\n[NEGATIVE] Metadata + VHDB clear non-human species selection")
    print(f"  Species with no human labels across metadata: {len(clear_negative_species)}")
    print(f"  Metadata-clear future candidate sequences: {len(metadata_candidates)}")
    print(f"  Metadata-clear species found in VHDB without human host: {len(vhdb_clear_negative_species)}")
    print(f"  Final future candidate sequences before model matching: {len(candidates)}")
    return candidates


def load_sarbecovirus_positive_pool() -> pd.DataFrame:
    excel_df = cov2.load_excel_results(COV2_EXCEL_PATH)
    our_df = cov2.load_our_results(SARBECO_PU_RESULTS_PATH)
    meta_df = cov2.load_metadata(SARS_META_PATH)
    if excel_df is None or our_df is None or meta_df is None:
        raise RuntimeError("Failed to load sarbecovirus positive source data.")

    merged = cov2.merge_results(excel_df, our_df, meta_df)
    merged["label"] = pd.to_numeric(merged["label"], errors="coerce")
    positives = merged[merged["label"] == 1].copy()
    positives["test_group"] = "sarbecovirus_positive"
    print("\n[POSITIVE] Sarbecovirus positive samples")
    print(f"  Positive samples with merged model predictions: {len(positives)}")
    return positives


def load_clear_negative_pool(clear_negative_candidates: pd.DataFrame) -> pd.DataFrame:
    excel_df = cov2.load_excel_results(ALL_FUTURE_EXCEL_PATH)
    our_df = cov2.load_our_results(ALL_FUTURE_PU_RESULTS_PATH)
    meta_df = cov2.load_metadata(METADATA_PATH)
    if excel_df is None or our_df is None or meta_df is None:
        raise RuntimeError("Failed to load all-future negative source data.")

    merged = cov2.merge_results(excel_df, our_df, meta_df)
    candidate_ids, candidate_base_ids = id_sets_from_metadata(clear_negative_candidates)
    mask = row_matches_ids(merged, candidate_ids, candidate_base_ids)
    negative_pool = merged[mask].copy()
    negative_pool["label"] = 0
    if "true_label" in negative_pool.columns:
        negative_pool["true_label_original"] = negative_pool["true_label"]
        negative_pool["true_label"] = 0
    negative_pool["test_group"] = "clear_negative_future"

    if "base_id" in negative_pool.columns:
        negative_pool = negative_pool.drop_duplicates("base_id", keep="first")

    print("\n[NEGATIVE] Clear non-human future samples with predictions")
    print(f"  Matched future negative candidates: {len(negative_pool)}")
    return negative_pool


def sample_negatives(negative_pool: pd.DataFrame) -> pd.DataFrame:
    # Only keep candidates for which every compared model produced a score, so
    # the box/violin distributions and the p values are computed on the same
    # n=100 records for all models.
    scored = negative_pool.copy()
    for _col in MODEL_COLUMNS:
        if _col in scored.columns:
            scored = scored[pd.to_numeric(scored[_col], errors="coerce").notna()]
    print(
        f"\n[NEGATIVE] Candidates with every model scored: {len(scored)}/{len(negative_pool)}"
    )
    if len(scored) < NEGATIVE_SAMPLE_SIZE:
        print(
            f"  [WARNING] Only {len(scored)} fully scored clear negatives available; "
            f"using all instead of {NEGATIVE_SAMPLE_SIZE}."
        )
        return scored.copy()
    return scored.sample(n=NEGATIVE_SAMPLE_SIZE, random_state=RANDOM_SEED).copy()


def save_selected_dataset(test_df: pd.DataFrame, positives: pd.DataFrame, negatives: pd.DataFrame) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    test_path = os.path.join(OUTPUT_DIR, "sarbecovirus_positive_clear_negative_test_set.csv")
    pos_path = os.path.join(OUTPUT_DIR, "selected_sarbecovirus_positive_samples.csv")
    neg_path = os.path.join(OUTPUT_DIR, "selected_clear_negative_future_samples.csv")
    debug_path = os.path.join(OUTPUT_DIR, "merged_model_predictions_debug.csv")

    test_df.to_csv(test_path, index=False)
    positives.to_csv(pos_path, index=False)
    negatives.to_csv(neg_path, index=False)

    debug_cols = []
    for col in ["test_group", "virus_ID", "ID", "refseq.id", "base_id", "label", "true_label"]:
        if col in test_df.columns and col not in debug_cols:
            debug_cols.append(col)
    debug_cols.extend([col for col in MODEL_COLUMNS if col in test_df.columns])
    test_df[debug_cols].to_csv(debug_path, index=False)

    print("\n[SAVE] Selected evaluation dataset")
    print(f"  Full test set: {test_path}")
    print(f"  Positives: {pos_path}")
    print(f"  Negatives: {neg_path}")
    print(f"  Debug predictions: {debug_path}")


def coerce_model_prediction_columns(test_df: pd.DataFrame) -> list:
    """Convert prediction columns to float before calling reused plotting code."""
    model_columns = []
    for col in MODEL_COLUMNS:
        if col not in test_df.columns:
            continue
        original_notna = test_df[col].notna().sum()
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce").astype(float)
        numeric_notna = test_df[col].notna().sum()
        if numeric_notna == 0:
            print(f"  [WARNING] Skipping {col}: no numeric predictions after conversion.")
            continue
        if numeric_notna < original_notna:
            print(
                f"  [WARNING] {col}: {original_notna - numeric_notna} non-numeric "
                "prediction values were set to NaN."
            )
        model_columns.append(col)
    return model_columns


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Holm step-down correction for a family of p values."""
    p_values = np.asarray(list(p_values), dtype=float)
    if p_values.size == 0:
        return p_values.copy()

    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    n_tests = p_values.size
    for rank, index in enumerate(order):
        corrected = min(1.0, (n_tests - rank) * p_values[index])
        running_max = max(running_max, corrected)
        adjusted[index] = running_max
    return adjusted


def p_value_label(p_value: float) -> Tuple[str, str]:
    """Return a compact adjusted-p label and conventional significance stars."""
    if not np.isfinite(p_value):
        return 'p_adj=NA', 'NA'
    if p_value < 1e-4:
        label = 'p_adj<0.0001'
    elif p_value < 0.01:
        label = f'p_adj={p_value:.3g}'
    else:
        label = f'p_adj={p_value:.3g}'

    if p_value < 1e-4:
        stars = '****'
    elif p_value < 0.001:
        stars = '***'
    elif p_value < 0.01:
        stars = '**'
    elif p_value < 0.05:
        stars = '*'
    else:
        stars = 'ns'
    return label, stars


def add_significance_bracket(
    ax,
    p_value: float,
    *,
    x1: float = 1.0,
    x2: float = 2.0,
    y: float = 1.025,
    text_ha: str = 'center',
    fontsize: float = BOXPLOT_FONT_SIZE,
) -> None:
    """Add a two-group bracket with Holm-adjusted p and significance stars."""
    p_label, stars = p_value_label(p_value)
    bracket_height = 0.022
    line_color = cov2.GAP_ANNOTATION_COLOR
    x_center = (x1 + x2) / 2.0
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + bracket_height, y + bracket_height, y],
        color=line_color,
        linewidth=0.65,
        clip_on=False,
    )
    ax.text(
        x_center,
        y + bracket_height + 0.009,
        # Stack the significance text at 7 pt so its width stays clear of the
        # upper-left legend on the narrow 60 mm canvas.
        f'{stars}\n{p_label}',
        ha=text_ha,
        va='bottom',
        fontsize=fontsize,
        color=line_color,
        linespacing=1.6,
        clip_on=False,
    )


def apply_boxplot_xticklabels(ax, labels: list, group_centers: np.ndarray) -> list:
    """Draw compact, editable model labels with an exact 5 pt suffix.

    The shared helper predates the current 7 pt figure typography and uses a
    fixed 0.84 suffix scale.  This local wrapper keeps the other figures
    unchanged while giving this 60 mm box plot an exact 5.0 pt VIBE/DNABERT
    suffix and a steep label orientation that prevents adjacent labels
    from colliding.  ``DeePac_vir`` is drawn as literal text in this plot.
    """
    ax.set_xticklabels([])
    label_artists = []
    for tick_x, label in zip(ax.get_xticks(), labels):
        if label in {'BERT-infect DNABERT', 'BERT-infect VIBE'}:
            artists = cov2.draw_editable_subscript_text(
                ax,
                tick_x,
                BOXPLOT_LABEL_Y,
                label,
                transform=ax.get_xaxis_transform(),
                fontsize=BOXPLOT_FONT_SIZE,
                color='black',
                ha='center',
                va='top',
                rotation=BOXPLOT_LABEL_ROTATION,
                clip_on=False,
                subscript_scale=BOXPLOT_SUBSCRIPT_FONT_SIZE / BOXPLOT_FONT_SIZE,
            )
        else:
            artists = [ax.text(
                tick_x,
                BOXPLOT_LABEL_Y,
                label,
                transform=ax.get_xaxis_transform(),
                fontsize=BOXPLOT_FONT_SIZE,
                color='black',
                ha='center',
                va='top',
                rotation=BOXPLOT_LABEL_ROTATION,
                clip_on=False,
            )]
        label_artists.append(artists)

    # The DNABERT/VIBE labels consist of separate editable Text artists.  Use
    # the actual rendered union bbox for every label and shift all of its
    # artists by the same x offset so the visual center is exactly on its
    # group center.  This also keeps ordinary labels on the same correction
    # path and avoids any font-metric approximation.
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for target_x, artists in zip(group_centers, label_artists):
        if not artists:
            continue
        label_bbox = Bbox.union([
            artist.get_window_extent(renderer)
            for artist in artists
        ])
        target_display_x = ax.transData.transform((float(target_x), 0.0))[0]
        delta_display_px = target_display_x - (
            label_bbox.x0 + label_bbox.width / 2.0
        )
        delta_points = delta_display_px * 72.0 / fig.dpi
        for artist in artists:
            # Keep each artist's data position and its composite helper's
            # local offsets intact; shift only the existing transform in
            # display-space points.
            artist.set_transform(offset_copy(
                artist.get_transform(),
                fig=fig,
                x=delta_points,
                y=0.0,
                units='points',
            ))

    fig.canvas.draw()
    return label_artists


def draw_violin(ax, center: float, values: np.ndarray, color: str,
                half_width: float = 0.17) -> None:
    """Half-symmetric violin with a median bar, clipped to the [0, 1] range.

    A manual KDE keeps the outline inside the probability axis even for
    heavily tied variables (e.g. the binary BLAST hits) where matplotlib's
    ``violinplot`` would spill outside the axis.
    """
    from scipy.stats import gaussian_kde

    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return
    if len(vals) == 1 or float(np.std(vals)) == 0.0:
        ax.scatter([center], [vals[0]], s=10.0, color=color,
                   edgecolors='#333333', linewidths=0.6, zorder=4)
        med = float(vals[0])
    else:
        kde = gaussian_kde(vals)
        # A fixed absolute bandwidth keeps multi-modal groups (EVHost's
        # bimodal clear-negatives, BLAST's binary hits) from being smoothed
        # into one blob; a relative bandwidth would scale with the spread.
        std = float(np.std(vals, ddof=1))
        kde.set_bandwidth(bw_method=0.06 / std)
        grid = np.linspace(0.0, 1.0, 481)
        dens = kde(grid)
        peak = float(dens.max())
        if peak <= 0:
            peak = 1.0
        dens = dens / peak * half_width
        # Cut near-zero-density tails and draw each contiguous segment
        # separately: a single fill_betweenx polygon would connect the gaps
        # with vertical artefacts at the modes' valleys.
        keep = dens > half_width * 0.03
        idx = np.where(keep)[0]
        for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(seg) < 3:
                continue
            g, d = grid[seg], dens[seg]
            if float(d.max()) < half_width * 0.05:
                # Too narrow to render as a violin (e.g. the handful of BLAST
                # hits): mark the mode with a small dot instead of letting the
                # collapsed outline degrade into a stray vertical hairline.
                top = float(g[int(np.argmax(d))])
                ax.scatter([center], [top], s=9.0, color=color,
                           edgecolors='#333333', linewidths=0.5, alpha=0.9, zorder=3)
                continue
            ax.fill_betweenx(g, center - d, center + d,
                             facecolor=color, edgecolor='none',
                             alpha=0.72, zorder=2)
            for side in (-1.0, 1.0):
                ax.plot(side * d + center, g, color='#333333',
                        linewidth=0.5, alpha=0.6, zorder=3)
        med = float(np.median(vals))
        q1, q3 = np.percentile(vals, [25, 75])
        for y in (q1, q3):
            ax.plot([center - half_width * 0.55, center + half_width * 0.55],
                    [y, y], color='#333333', linewidth=0.5, alpha=0.8, zorder=3)
    ax.plot([center - half_width * 0.7, center + half_width * 0.7],
            [med, med], color='#111111', linewidth=1.0, zorder=4)

def plot_probability_boxplot_with_significance(
    merged_df: pd.DataFrame,
    model_columns: list,
    output_path: str,
) -> None:
    """Plot group-wise probability violins with Holm-adjusted p values.

    The positive and clear-negative sequences are distinct samples, so each
    model is tested with a two-sided independent-sample Mann–Whitney U test.
    P values are Holm-adjusted across the models shown in this figure.
    """
    print("\n[PLOT] Creating probability box plot with significance annotations...")

    y_true = pd.to_numeric(merged_df['label'], errors='coerce').to_numpy(dtype=float)
    model_data = []
    stats_rows = []
    raw_p_values = []

    for col in model_columns:
        if col not in merged_df.columns:
            continue

        y_prob = pd.to_numeric(merged_df[col], errors='coerce').to_numpy(dtype=float)
        valid = np.isfinite(y_true) & np.isfinite(y_prob)
        nonhuman = y_prob[valid & (y_true == 0)]
        human = y_prob[valid & (y_true == 1)]

        if len(nonhuman) > 0 and len(human) > 0:
            u_stat, p_value = stats.mannwhitneyu(
                human,
                nonhuman,
                alternative='two-sided',
                method='asymptotic',
            )
        else:
            u_stat, p_value = np.nan, np.nan

        model_data.append((col, nonhuman, human))
        stats_rows.append({
            'model': cov2.MODEL_MAPPING.get(col, col),
            'model_col': col,
            'n_nonhuman': int(len(nonhuman)),
            'n_human': int(len(human)),
            'nonhuman_median': float(np.median(nonhuman)) if len(nonhuman) else np.nan,
            'human_median': float(np.median(human)) if len(human) else np.nan,
            'nonhuman_mean': float(np.mean(nonhuman)) if len(nonhuman) else np.nan,
            'human_mean': float(np.mean(human)) if len(human) else np.nan,
            'mannwhitney_u': float(u_stat) if np.isfinite(u_stat) else np.nan,
            'p_value_raw': float(p_value) if np.isfinite(p_value) else np.nan,
            'test': 'Mann-Whitney U, two-sided, asymptotic',
        })
        raw_p_values.append(p_value)

    adjusted_p_values = holm_adjust(raw_p_values)
    for row, p_adj in zip(stats_rows, adjusted_p_values):
        row['p_value_holm'] = float(p_adj) if np.isfinite(p_adj) else np.nan
        row['significance_holm'] = p_value_label(p_adj)[1]

    n_models = len(model_data)
    if n_models == 0:
        print('  [WARNING] No model columns available for box plot.')
        return

    display_names = [cov2.MODEL_MAPPING.get(col, col) for col, _, _ in model_data]
    label_layout = cov2.categorical_axis_layout(display_names, multi_panel_cols=1)
    # 预计用途：紧凑单面板图；7 个模型在同一坐标轴上比较两组概率。
    # Use the exact categorical-axis sizing rule of score_gap_comparison, then
    # cap the panel at the requested 60 mm overall width.
    fig_width_cm = min(PLOT_WIDTH_CM, label_layout['panel_width_cm'])
    # Steep labels prevent the two long BERT-infect names from colliding on the
    # 60 mm canvas; the added height reserves their typographic footprint.
    fig_height_cm = cov2.clamp(
        fig_width_cm * 0.88 + 2.1,
        cov2.MIN_HEIGHT_CM,
        cov2.MAX_HEIGHT_CM,
    )
    fig = plt.figure(figsize=cov2.figure_size_from_cm_raw(fig_width_cm, fig_height_cm))
    ax = fig.add_subplot(1, 1, 1)
    cov2.style_nature_axes(ax, x_minor=False, y_minor=True)
    ax.tick_params(axis='y', which='major', labelsize=BOXPLOT_FONT_SIZE)

    group_centers = np.arange(1.0, n_models + 1.0)
    group_offset = 0.22
    box_positions = {
        col: (float(group_centers[idx] - group_offset), float(group_centers[idx] + group_offset))
        for idx, (col, _, _) in enumerate(model_data)
    }
    for idx, ((col, nonhuman, human), row) in enumerate(zip(model_data, stats_rows)):
        nonhuman_x, human_x = box_positions[col]

        draw_violin(ax, nonhuman_x, nonhuman, cov2.NONHUMAN_COLOR)
        draw_violin(ax, human_x, human, cov2.HUMAN_COLOR)

        # EVHost is strongly bimodal in the clear-negative group. Show its
        # actual observations with a small, deterministic horizontal jitter;
        # do not remove or reclassify the high-probability cluster.
        if col == 'BioMLP_Fusion':
            jitter_rng = np.random.default_rng(RANDOM_SEED)
            for x_position, values in ((nonhuman_x, nonhuman), (human_x, human)):
                finite_values = values[np.isfinite(values)]
                if len(finite_values):
                    jitter = jitter_rng.uniform(-0.075, 0.075, size=len(finite_values))
                    scatter = ax.scatter(
                        np.full(len(finite_values), x_position) + jitter,
                        finite_values,
                        s=8.0,
                        color='#3f3f3f',
                        alpha=0.38,
                        linewidths=0,
                        zorder=3,
                    )
        ax.axhline(
            y=cov2.THRESHOLD,
            color=cov2.REFERENCE_COLOR,
            linestyle='--',
            linewidth=cov2.REFERENCE_LINEWIDTH,
            alpha=0.55,
        )
        # Add left breathing room for the first 45° label on the fixed-width
        # canvas; the right side is handled by right-aligned annotations.
        ax.set_xlim(0.0, n_models + 0.5)
        ax.set_ylim(0.0, 1.17)
        # Significance is intentionally annotated only for the EVHost pair.
        if col == 'BioMLP_Fusion':
            add_significance_bracket(
                ax,
                row['p_value_holm'],
                x1=nonhuman_x,
                x2=human_x,
                y=1.035,
                text_ha='right',
            )

    ax.set_xticks(group_centers)
    ax.set_xlabel('')
    ax.set_ylabel('Predicted probability', fontsize=BOXPLOT_FONT_SIZE)
    ax.grid(axis='y', alpha=cov2.GRID_ALPHA, linestyle='--', linewidth=cov2.GRID_LINEWIDTH)

    legend_handles = [
        mpl.patches.Patch(
            facecolor=cov2.NONHUMAN_COLOR,
            edgecolor='#333333',
            linewidth=0.5,
            alpha=0.72,
            label='Non-human',
        ),
        mpl.patches.Patch(
            facecolor=cov2.HUMAN_COLOR,
            edgecolor='#333333',
            linewidth=0.5,
            alpha=0.72,
            label='Human',
        ),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc='upper left',
        ncol=1,
        frameon=False,
        framealpha=0.0,
        borderaxespad=0.0,
        handletextpad=0.35,
        columnspacing=1.0,
        fontsize=BOXPLOT_FONT_SIZE,
    )

    fig.suptitle(
        'CoV2-related: Probability Distributions by Group',
        fontsize=BOXPLOT_FONT_SIZE,
        fontweight='normal',
        y=0.972,
    )
    # Statistical definitions and test details are retained in the companion
    # ``*_stats.csv`` file.  Do not place a long footnote outside this compact
    # single-panel canvas: tight bounding-box export would expand the PDF
    # beyond the reference width.
    # Reserve the same compact rotated-label margin used by the reference
    # single-panel layout; this keeps the lowered suffixes clear of the axis.
    fig.subplots_adjust(
        left=0.18,
        right=0.995,
        top=0.90,
        bottom=BOXPLOT_BOTTOM_MARGIN,
    )
    # Draw all labels only after the final subplot geometry is fixed.  The
    # helper then corrects each rendered label's union-bbox center to the
    # corresponding two-box group center while preserving editable artists.
    apply_boxplot_xticklabels(ax, display_names, group_centers)
    cov2.style_nature_legend(fig, legend)
    legend.get_frame().set_visible(False)

    cov2.save_plot_with_pdf(fig, output_path)
    output_root, _ = os.path.splitext(output_path)
    svg_path = f'{output_root}.svg'
    # Match the fixed-width PDF/PNG export; suspend the shared tight-bbox
    # rcParam explicitly because bbox_inches=None otherwise inherits it.
    previous_bbox = mpl.rcParams.get('savefig.bbox')
    try:
        mpl.rcParams['savefig.bbox'] = None
        fig.savefig(svg_path, format='svg', bbox_inches=None, pad_inches=0, facecolor='white')
    finally:
        mpl.rcParams['savefig.bbox'] = previous_bbox
    print(f'  Saved: {svg_path}')

    stats_path = f'{output_root}_stats.csv'
    pd.DataFrame(stats_rows).to_csv(stats_path, index=False)
    print(f'  Saved statistics: {stats_path}')
    plt.close(fig)


def main() -> None:
    required = {"all_future_predictions.csv": ALL_FUTURE_PU_RESULTS_PATH, "all_future_data_compare.xlsx": ALL_FUTURE_EXCEL_PATH, "000_supplementary_table_2.txt": METADATA_PATH, "virushostdb.tsv": VHDB_TSV}
    missing = [name for name, path in required.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing) + ". Download the BERT-infect reference files from the BERT-infect GitHub repository or their original publication.")
    print("=" * 80)
    print("Sarbecovirus Positive vs Clear-Negative Future Model Comparison")
    print("=" * 80)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Make any internal output references from imported plotting utilities point
    # to this run's directory.
    cov2.OUTPUT_DIR = OUTPUT_DIR

    metadata_df = read_metadata(METADATA_PATH)
    print("\n[LOAD] Loading VHDB for negative-sample validation...")
    vhdb_indexes = load_vhdb(VHDB_TSV)
    clear_negative_candidates = build_clear_negative_candidates(metadata_df, vhdb_indexes)
    clear_negative_candidates.to_csv(
        os.path.join(OUTPUT_DIR, "clear_negative_future_candidate_metadata.csv"),
        index=False,
    )

    positives = load_sarbecovirus_positive_pool()
    negative_pool = load_clear_negative_pool(clear_negative_candidates)
    negatives = sample_negatives(negative_pool)

    test_df = pd.concat([positives, negatives], ignore_index=True, sort=False)
    test_df["label"] = pd.to_numeric(test_df["label"], errors="coerce").astype(int)
    model_columns = coerce_model_prediction_columns(test_df)

    print("\n[DATASET] Final test set")
    print(f"  Total samples: {len(test_df)}")
    print(f"  Positives: {(test_df['label'] == 1).sum()}")
    print(f"  Negatives: {(test_df['label'] == 0).sum()}")

    save_selected_dataset(test_df, positives, negatives)

    print(f"\n[EVAL] Model columns: {model_columns}")
    if not model_columns:
        raise RuntimeError("No model prediction columns found in the final test set.")

    # Apply the common 60 mm figure width before any output plot is created.
    configure_fixed_plot_width()
    results = cov2.evaluate_all_models(test_df, model_columns)
    cov2.plot_metrics_comparison(results, os.path.join(OUTPUT_DIR, "metrics_comparison.png"))
    cov2.plot_roc_curves(test_df, model_columns, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    cov2.plot_pr_curves(test_df, model_columns, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    plot_probability_boxplot_with_significance(
        test_df,
        model_columns,
        os.path.join(OUTPUT_DIR, "probability_distributions.png"),
    )
    cov2.plot_score_gap_comparison(test_df, model_columns, os.path.join(OUTPUT_DIR, "score_gap_comparison.png"))
    cov2.plot_calibration_comparison(test_df, model_columns, os.path.join(OUTPUT_DIR, "calibration_curves.png"))
    cov2.create_results_table(results, os.path.join(OUTPUT_DIR, "comparison_results.csv"))

    print("\n" + "=" * 80)
    print("Comparison completed!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

