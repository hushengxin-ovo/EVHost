# Data provenance: 000_supplementary_table_2.txt and 000_supplementary_table_4.txt
# are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare curated novel-taxon positives against clear negatives.

This script is the successor of the former
``compare_sarbecovirus_positive_clear_negative_models.py`` (replaced by this
file).  It differs from that legacy workflow in the source of the positive
samples and in how the negative pool is intersected with the common
comparable subset:

  1. Positive samples: the audited novel taxa of Figure 3a, read from the
     upstream research table ``post2018_species_table.csv`` (rows whose
     ``Species_group`` is one of the ``FIGURE3A_GROUPS`` names).  After the
     2026-11 decision the curated Figure-3b positive set uses all 7 audited
     novel taxa (SARS-CoV-2, Beiji nairovirus, Langya virus, Human
     circovirus 1, Quebec polyomavirus, Anellovirus CY subtype, Brazilian
     mammarenavirus) instead of only the 5 literature-confirmed post-2018
     emergences; the two additional taxa are annotated
     ``truly_post_2018 == 'no'`` in the upstream table but belong to the
     audited Fig-3a novel set, so group selection filters on the
     ``Species_group`` names rather than on that column.
  2. Negative samples: the legacy clear-negative species definition (species
     with no human label anywhere in the BERT-infect metadata and no human
     host record in Virus-Host DB), intersected with the ``label == 0`` rows
     of the bundled ``all_future_predictions.csv`` (the common comparable
     subset is built so that all 8 model score columns are non-NaN by
     construction).

Positive-sample lineage
-----------------------
The novel species-group list is read directly from the upstream
``post2018_species_table.csv``: the seven ``FIGURE3A_GROUPS`` names are
matched against its ``Species_group`` column.  Group members
are expanded from the ``species_names_in_group`` column (semicolon separated)
so that merged alias rows (Human hepatitis circovirus -> Human circovirus 1)
are assigned to the correct group.  Species grouping follows the same
pipeline as the upstream post-2018 analysis: metadata (table 2 + table 4) are
mapped by ``virus_ID``/``base_id`` to ``Species``, canonicalized
(``canonical_species_name``, which collapses the Japanese encephalitis virus
taxon alias), and collapsed with ``derive_species_group``.  The expected
positive count is 113 = 95 SARS-CoV-2 + 10 Beiji nairovirus + 1 Langya virus
+ 3 Anellovirus CY subtype + 2 Human circovirus 1 (including the merged HHCV
rows) + 1 Brazilian mammarenavirus + 1 Quebec polyomavirus; the script
asserts the actual count.

Negative samples
----------------
The species-level clear-negative definition is the one used by the legacy
workflow (every label of the species in the BERT-infect metadata is non-human
with no missing labels, and VHDB reports no human host).  Candidates are then
intersected with the ``label == 0`` rows of the bundled
``all_future_predictions.csv`` through the ``virus_ID``/``base_id`` matching
chain.  When the VHDB file is not
available the script falls back to the metadata-only definition and records
that fact in the log.  Sampling uses the fixed seed ``RANDOM_SEED = 123`` and
draws as many negatives as there are positives.

Negative resampling replicates (--replicates R)
------------------------------------------------
R = 1 (default): identical to the legacy single run - negatives are drawn
from the clear-negative pool (fully scored by construction) with
``random_state = 123``, matched 1:1 to the positives, and the full figure set
is produced.

R > 1: the positive set stays fixed; the base artifacts (dataset CSVs + full
figure set) still come from the seed-123 representative draw (identical to
R = 1).  Additionally R independent negative draws are evaluated (draw r uses
``random_state = 123 * 10000 + r``, r = 0..R-1).  Each replicate only computes
AUC/AP/Accuracy/Precision/Recall/F1/FPR/FNR for the 7 compared models (no
re-plotting) and produces ``metrics_replicates.csv`` (long table, R x 7
rows), ``metrics_replicates_summary.csv`` (per-model mean/sd/95% CI, normal
approximation mean +/- 1.96*sd/sqrt(R)), and
``auroc_replicates_distribution.png/.pdf``.

FPR/FNR convention
------------------
FPR and FNR are counted directly from the score columns at the shared 0.5
decision threshold (FPR = FP/n_negative, FNR = FN/n_positive = 1 - recall).
FPR cannot be back-derived from precision (precision is a 0/0 indeterminate
form when TP = 0).  The R = 1 ``comparison_results.csv`` written by
``compare_cov2_models.create_results_table`` is augmented with FPR/FNR
columns by this script.  CSV model names always use the plain-text
``cov2.MODEL_MAPPING`` display names (mathtext names only appear inside
figures).

Code reuse
----------
Shared cross-model evaluation and plotting utilities are imported from the
sibling module ``compare_cov2_models.py``; metadata loading and species-group
derivation helpers are loaded from ``novel_future_species_predictions.py``.
The plotting/statistics functions of the legacy sarbecovirus script (60 mm
figure monkeypatches, probability violin panel, editable subscript labels)
are embedded in this file because that script was replaced by this one.
Figure titles produced by the shared code have their "CoV2-related" prefix
rewritten to "Post-2018 novel" at runtime, and the positive ``test_group``
value is ``post2018_novel_positive``.  The legacy sarbecovirus results are
never modified.

Inputs
------
Under ``EVHOST_DATA_ROOT`` (default ``<repo>/data``; see ``data/README.md``):

  - ``bert_infect_dataset/000_supplementary_table_2.txt`` (required,
    external): BERT-infect main metadata; source of the clear-negative
    species definition and of the species mapping.
  - ``bert_infect_dataset/000_supplementary_table_4.txt`` (required,
    external): BERT-infect SARS-CoV-2 metadata; second metadata source for
    the species mapping.
  - ``all_future_predictions.csv`` (required, bundled; override with
    ``EVHOST_COMMON_SUBSET``): the common comparable subset, 17 columns:
    ``virus_ID``, ``refseq.id``, ``base_id``, ``Family``, ``Genus``,
    ``Species``, ``label``, ``true_label``, the 8 model score columns
    (``dnabert``, ``vibe``, ``deepac``, ``zoonotic_rank``, ``blast``,
    ``kNN``, ``BioMLP_Fusion``, ``BioMLP_Binary``) and ``_match_src``.
  - ``post2018_species_table.csv`` (required, bundled; override with
    ``EVHOST_POST2018_SPECIES_TABLE``): post-2018 species table with
    ``Species_group``, ``species_names_in_group`` and ``truly_post_2018``
    columns; the positive groups are the seven ``FIGURE3A_GROUPS`` names
    (selected by ``Species_group`` membership, not by ``truly_post_2018``).
  - ``external/vhdb/virushostdb.tsv`` (optional, external): Virus-Host DB
    lookup table; when absent the clear-negative definition falls back to
    metadata only.

Under ``EVHOST_OUTPUT_ROOT`` (default ``<repo>/outputs``):

  - ``sarbecovirus_positive_clear_negative_comparison/comparison_results.csv``
    (optional): legacy artifact produced by the former sarbecovirus workflow
    that this script replaces.  It is no longer generated by any bundled
    script; obtain it from a previous run of that legacy workflow.  When the
    file is missing, only the post-2018 metrics are reported.

Sibling modules (bundled): ``compare_cov2_models.py``,
``novel_future_species_predictions.py``, ``find_mislabeled_negatives.py``.

Outputs
-------
All artifacts are written to
``{EVHOST_OUTPUT_ROOT}/post2018_positive_clear_negative_comparison/``:

  - ``post2018_positive_clear_negative_test_set.csv`` and the two
    ``selected_*_samples.csv`` selection tables
    (R = 1 representative draw, seed 123).
  - ``merged_model_predictions_debug.csv``,
    ``clear_negative_future_candidate_metadata.csv``, and (when VHDB is
    available) ``metadata_clear_negative_vhdb_host_lookup.csv``.
  - Full figure set: ``metrics_comparison``, ``roc_curves``,
    ``pr_curves``, ``probability_distributions`` (+ ``_stats.csv``),
    ``score_gap_comparison``, ``calibration_curves``
    (PNG + PDF, PDF/SVG text kept editable).
  - ``comparison_results.csv`` (R = 1 model table, augmented with FPR/FNR).
  - ``post2018_vs_sarbecovirus_metrics_comparison.csv`` (side-by-side
    comparison with the legacy sarbecovirus workflow, when its artifact is
    available).
  - For ``--replicates R`` with R > 1: ``metrics_replicates.csv``
    (R x 7 long table), ``metrics_replicates_summary.csv``, and
    ``auroc_replicates_distribution.png/.pdf``.
"""

import argparse
import contextlib
import importlib.util
import io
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)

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
# Defaults follow the layout documented in data/README.md: external inputs
# under EVHOST_DATA_ROOT, generated outputs under EVHOST_OUTPUT_ROOT.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", os.path.join(REPO_ROOT, "data")),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", os.path.join(REPO_ROOT, "outputs")),
}
DATA_DIR = CONFIG["data_root"]

# BERT-infect supplementary metadata (external inputs, see data/README.md).
METADATA_PATH = os.path.join(DATA_DIR, "bert_infect_dataset/000_supplementary_table_2.txt")
SARS_META_TABLE4_PATH = os.path.join(DATA_DIR, "bert_infect_dataset/000_supplementary_table_4.txt")
METADATA_SOURCES = [
    ("main", METADATA_PATH),
    ("sars", SARS_META_TABLE4_PATH),
]
VHDB_TSV = os.path.join(DATA_DIR, "external/vhdb/virushostdb.tsv")

# Bundled common comparable subset (17 columns incl. the 8 model score
# columns) and post-2018 species table, shipped inside the data directory.
COMMON_SUBSET_CSV = os.environ.get(
    "EVHOST_COMMON_SUBSET", os.path.join(DATA_DIR, "all_future_predictions.csv"))
SPECIES_TABLE_CSV = os.environ.get(
    "EVHOST_POST2018_SPECIES_TABLE", os.path.join(DATA_DIR, "post2018_species_table.csv"))

# Optional legacy artifact of the former sarbecovirus workflow that this
# script replaces; produced by a previous run of that workflow, not by any
# bundled script.
LEGACY_SARBECO_RESULTS_CSV = os.path.join(
    CONFIG["output_root"], "sarbecovirus_positive_clear_negative_comparison", "comparison_results.csv"
)

# Sibling analysis module providing metadata loading and species-group
# derivation helpers (loaded lazily to keep import-time side effects local).
NOVEL_SCRIPT = os.path.join(HERE, "novel_future_species_predictions.py")

OUTPUT_DIR = os.path.join(CONFIG["output_root"], "post2018_positive_clear_negative_comparison")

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

# Compared model set (7 models), identical to the legacy workflow; the
# zero-NaN check below covers all 8 score columns.
MODEL_COLUMNS = [
    "dnabert",
    "vibe",
    "deepac",
    "zoonotic_rank",
    "blast",
    "kNN",
    "BioMLP_Fusion",
]
ALL_SCORE_COLUMNS = [
    "dnabert", "vibe", "deepac", "zoonotic_rank",
    "blast", "kNN", "BioMLP_Fusion", "BioMLP_Binary",
]

# 2026-11 decision: the curated Fig-3b positive set uses all 7 audited novel
# taxa of Fig 3a (absent from the pre-2018 training data) instead of only the
# 5 literature-confirmed post-2018 emergences.  Anellovirus CY subtype and
# Brazilian mammarenavirus are annotated ``truly_post_2018 == 'no'`` in the
# upstream table but belong to the audited Fig-3a novel set, so group
# selection filters on these ``Species_group`` names rather than on that
# column.
FIGURE3A_GROUPS = {
    "SARS-CoV-2", "Beiji nairovirus", "Langya virus",
    "Human circovirus 1", "Quebec polyomavirus",
    "Anellovirus CY subtype", "Brazilian mammarenavirus",
}
EXPECTED_POSITIVE_COUNT = 113  # 95+10+1+3+2+1+1 by group (see docstring)


def _load_module(name: str, path: str):
    """Import a sibling script by file path without triggering its main()."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canonical_species_name(species: object) -> str:
    """Canonicalize species names for cross-table matching.

    This mirrors the species canonicalization used by
    ``scripts/analysis/true_positive_unique_discovery.py`` upstream: one
    species is recorded under two names in the source metadata (the
    deprecated Japanese encephalitis virus taxon label), and influenza A
    subtype strings are collapsed onto their display name.
    """
    text = str(species).strip()
    if not text or text == "nan":
        return ""
    if text.lower().startswith("influenza a virus"):
        return "Influenza A virus"
    species_aliases = {"Orthoflavivirus japonicum": "Japanese encephalitis virus"}
    return species_aliases.get(text, text)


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


def metadata_only_clear_negative_candidates(metadata_df: pd.DataFrame) -> pd.DataFrame:
    """Fallback clear-negative selection when the VHDB file is unavailable.

    Uses the metadata-only criterion of the legacy definition: every label of
    the species in the metadata is non-human and no label is missing.
    """
    species_col = first_existing_column(
        metadata_df, ["Species", "species", "Organism_Name", "organism_name", "name"])
    df = metadata_df.copy()
    df["_species_norm"] = df[species_col].astype(str).str.strip()
    df["_human_label"] = derive_human_label(df)
    df["_is_future"] = future_mask_from_metadata(df)

    valid_species = (df["_species_norm"].notna() & (df["_species_norm"] != "")
                     & (df["_species_norm"].str.lower() != "nan"))
    species_groups = df.loc[valid_species].groupby("_species_norm")["_human_label"]
    has_human = species_groups.max()
    has_unknown = species_groups.apply(lambda values: values.isna().any())
    clear_species = set(has_human[(has_human == 0) & (~has_unknown)].index)

    candidates = df[df["_is_future"] & df["_species_norm"].isin(clear_species)
                    & (df["_human_label"] == 0)].copy()
    id_col = first_existing_column(
        candidates, ["ID", "Accession", "accession", "virus_ID", "refseq.id"])
    if id_col is not None:
        candidates["_base_id"] = base_id_series(candidates[id_col])
        candidates = candidates.drop_duplicates("_base_id", keep="first")
    print("\n[NEGATIVE] Metadata-only clear non-human species selection "
          "(VHDB unavailable, fallback)")
    print(f"  Species with no human labels across metadata: {len(clear_species)}")
    print(f"  Future candidate sequences: {len(candidates)}")
    return candidates


def load_truly_post2018_groups():
    """Read the audited Fig-3a novel species groups (traceable lineage).

    Returns ``(groups, member_map)``: groups are the table rows whose
    ``Species_group`` is one of the ``FIGURE3A_GROUPS`` names (all 7 audited
    novel taxa, including the two annotated ``truly_post_2018 == 'no'``), and
    ``member_map`` maps each group to the
    set of member species names expanded from ``species_names_in_group``
    (semicolon separated) plus the group name itself, so that alias rows
    merged after sequence verification (Human hepatitis circovirus ->
    Human circovirus 1) are assigned to the correct group during positive
    matching.
    """
    table = pd.read_csv(SPECIES_TABLE_CSV)
    yes = table[table["Species_group"].isin(FIGURE3A_GROUPS)]
    groups = sorted(yes["Species_group"].tolist())
    member_map = {}
    for _, row in yes.iterrows():
        members = {m.strip() for m in str(row["species_names_in_group"]).split(";")
                   if m.strip() and m.strip().lower() != "nan"}
        members.add(row["Species_group"])
        member_map[row["Species_group"]] = members
    print(f"[POSITIVE] Fig-3a novel species groups from {SPECIES_TABLE_CSV}: {len(groups)}")
    for group in groups:
        print(f"    - {group}  (members: {sorted(member_map[group])})")
    missing = FIGURE3A_GROUPS - set(groups)
    if missing:
        raise ValueError(f"Species table missing expected novel groups: {missing}")
    return groups, member_map


def build_common_species_groups() -> pd.DataFrame:
    """Annotate each bundled common-subset row (all_future_predictions.csv)
    with its species group.

    Uses the same species pipeline as the upstream post-2018 analysis:
    metadata (tables 2 + 4) are mapped by virus_ID/base_id to Species, then
    canonicalized and collapsed with ``derive_species_group``.
    """
    novel = _load_module("evhost_analysis_novel_future_species_predictions", NOVEL_SCRIPT)

    tables = []
    for source_name, path in METADATA_SOURCES:
        table = novel.load_one_metadata_table(source_name, path)
        if len(table) > 0:
            tables.append(table)
    if not tables:
        raise FileNotFoundError("No metadata tables could be loaded.")
    meta = pd.concat(tables, ignore_index=True, sort=False)

    id2sp = {}
    for _, row in meta.iterrows():
        sp = row.get("Species")
        if not isinstance(sp, str) or not sp or sp == "nan":
            continue
        for key in (row.get("ID"), row.get("base_id")):
            if isinstance(key, str) and key and key != "nan":
                id2sp.setdefault(key, sp)

    df = pd.read_csv(COMMON_SUBSET_CSV)
    df["ID"] = df["virus_ID"].astype(str).str.strip()
    sp = df["ID"].map(id2sp)
    sp = sp.fillna(df["base_id"].astype(str).map(id2sp))
    sp = sp.astype(str).str.strip()
    sp = sp.mask(sp.isin(["", "nan", "None"]))
    df["Species_canon"] = sp.map(
        lambda v: canonical_species_name(v) if isinstance(v, str) else v)
    df["Species_group"] = df["Species_canon"].map(
        lambda v: novel.derive_species_group(v) if isinstance(v, str) else "")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    print(f"[LOAD] common comparable subset with species groups: {len(df)} rows, "
          f"{int((df['label'] == 1).sum())} positives")
    return df


def load_post2018_positive_pool(common_df: pd.DataFrame, groups: list,
                                member_map: dict) -> pd.DataFrame:
    """Select positives by member names expanded from species_names_in_group.

    Merged alias rows (for example HHCV rows merged into Human circovirus 1)
    are assigned to their host group through the expanded member map.
    """
    sp2group = {}
    for group in groups:
        for member in member_map[group]:
            sp2group[member] = group
    positives = common_df[
        (common_df["label"] == 1)
        & (common_df["Species_canon"].isin(sp2group))].copy()
    positives["test_group"] = "post2018_novel_positive"
    positives["positive_species_group"] = positives["Species_canon"].map(sp2group)
    print(f"\n[POSITIVE] Post-2018 novel positive samples: {len(positives)} "
          f"(expected {EXPECTED_POSITIVE_COUNT} = 95+10+1+3+2+1+1)")
    if len(positives) != EXPECTED_POSITIVE_COUNT:
        raise AssertionError(
            f"positive count {len(positives)} != expected {EXPECTED_POSITIVE_COUNT}")
    composition = (positives.groupby("positive_species_group")["label"]
                   .size().sort_values(ascending=False))
    print("  per-species-group composition:")
    for name, count in composition.items():
        print(f"    {name}: {count}")
    if set(composition.index) != set(groups):
        raise AssertionError(
            f"positive groups {sorted(composition.index)} != {groups}")
    return positives


def load_clear_negative_pool_from_common(common_df: pd.DataFrame,
                                         candidates: pd.DataFrame) -> pd.DataFrame:
    """Intersect clear-negative candidates with the common subset's label==0
    rows.

    The common subset is built so that all 8 model score columns are non-NaN
    by construction, so no extra per-model filtering is needed here.
    """
    candidate_ids, candidate_base_ids = id_sets_from_metadata(candidates)
    mask = row_matches_ids(common_df, candidate_ids, candidate_base_ids)
    pool = common_df[mask & (common_df["label"] == 0)].copy()
    pool["label"] = 0
    pool["true_label_original"] = pool["true_label"]
    pool["true_label"] = 0
    pool["test_group"] = "clear_negative_future"
    pool = pool.drop_duplicates("base_id", keep="first")
    print("\n[NEGATIVE] Clear non-human candidates inside common subset v2")
    print(f"  Negative pool (label==0, fully scored by construction): {len(pool)}")
    return pool


def sample_negatives(negative_pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw n negatives with a fixed seed, or the whole pool if it is smaller."""
    if len(negative_pool) < n:
        print(f"  [WARNING] negative pool {len(negative_pool)} < positives {n}; "
              "using the whole pool.")
        return negative_pool.copy()
    sampled = negative_pool.sample(n=n, random_state=seed).copy()
    print(f"  Sampled negatives: {len(sampled)} (random_state={seed}) == positives {n}")
    return sampled


def install_post2018_title_patch():
    """Rewrite 'CoV2-related' to 'Post-2018 novel' in reused figure titles.

    Must be installed before ``configure_fixed_plot_width()`` so the
    monkeypatches of that function wrap the already-patched methods.
    """
    original_set_title = Axes.set_title
    original_fig_suptitle = Figure.suptitle
    original_plt_suptitle = plt.suptitle

    def _patch(text):
        return text.replace("CoV2-related", "Post-2018 novel") if isinstance(text, str) else text

    def patched_set_title(ax, label, *args, **kwargs):
        return original_set_title(ax, _patch(label), *args, **kwargs)

    def patched_fig_suptitle(self, t, *args, **kwargs):
        return original_fig_suptitle(self, _patch(t), *args, **kwargs)

    def patched_plt_suptitle(t, *args, **kwargs):
        return original_plt_suptitle(_patch(t), *args, **kwargs)

    Axes.set_title = patched_set_title
    Figure.suptitle = patched_fig_suptitle
    plt.suptitle = patched_plt_suptitle


def save_selected_dataset(test_df: pd.DataFrame, positives: pd.DataFrame,
                          negatives: pd.DataFrame) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    test_path = os.path.join(OUTPUT_DIR, "post2018_positive_clear_negative_test_set.csv")
    pos_path = os.path.join(OUTPUT_DIR, "selected_post2018_novel_positive_samples.csv")
    neg_path = os.path.join(OUTPUT_DIR, "selected_clear_negative_future_samples.csv")
    debug_path = os.path.join(OUTPUT_DIR, "merged_model_predictions_debug.csv")
    test_df.to_csv(test_path, index=False)
    positives.to_csv(pos_path, index=False)
    negatives.to_csv(neg_path, index=False)
    debug_cols = [c for c in ["test_group", "virus_ID", "ID", "refseq.id", "base_id",
                              "label", "true_label", "Species_group",
                              "positive_species_group"]
                  if c in test_df.columns]
    debug_cols += [c for c in ALL_SCORE_COLUMNS if c in test_df.columns]
    test_df[debug_cols].to_csv(debug_path, index=False)
    print("\n[SAVE] Selected evaluation dataset")
    for path in (test_path, pos_path, neg_path, debug_path):
        print(f"  Saved: {path}")


def compare_with_sarbecovirus(results, model_columns) -> pd.DataFrame:
    """Side-by-side comparison with the legacy sarbecovirus workflow results.

    The legacy ``comparison_results.csv`` is an artifact of the former
    workflow this script replaces; when it is not present locally, only the
    post-2018 metrics are reported.
    """
    rows = []
    for col in model_columns:
        if col in results:
            rows.append({"model": cov2.MODEL_MAPPING.get(col, col),
                         "AUC_post2018": results[col]["auc"],
                         "AP_post2018": results[col]["ap"],
                         "F1_post2018": results[col]["f1"]})
    new_tbl = pd.DataFrame(rows)
    if os.path.exists(LEGACY_SARBECO_RESULTS_CSV):
        old = pd.read_csv(LEGACY_SARBECO_RESULTS_CSV)
        old = old.rename(columns={"AUC": "AUC_sarbecovirus", "AP": "AP_sarbecovirus",
                                  "F1": "F1_sarbecovirus"})
        merged = new_tbl.merge(
            old[["Model", "AUC_sarbecovirus", "AP_sarbecovirus", "F1_sarbecovirus"]],
            left_on="model", right_on="Model", how="left").drop(columns=["Model"])
    else:
        print("  [NOTE] legacy sarbecovirus comparison_results.csv not found locally; "
              "reporting post2018 metrics only.")
        merged = new_tbl
    merged = merged.sort_values("AUC_post2018", ascending=False)
    out_path = os.path.join(OUTPUT_DIR, "post2018_vs_sarbecovirus_metrics_comparison.csv")
    merged.to_csv(out_path, index=False)
    print("\n[COMPARE] post2018 novel positives vs original sarbecovirus positives "
          "(clear-negative background, per-model metrics)")
    print(merged.to_string(index=False))
    print(f"  Saved: {out_path}")
    return merged


def compute_fpr_fnr(test_df: pd.DataFrame, model_columns: list,
                    threshold: float = 0.5) -> dict:
    """Compute FPR = FP/n_negative and FNR = FN/n_positive (= 1 - recall).

    FPR cannot be back-derived from precision (precision is a 0/0
    indeterminate form when TP = 0), so predictions are counted directly from
    the score columns at each model's shared decision threshold
    (``cov2.THRESHOLD`` = 0.5).
    """
    y_true_all = pd.to_numeric(test_df["label"], errors="coerce").to_numpy(dtype=float)
    out = {}
    for col in model_columns:
        y_prob = pd.to_numeric(test_df[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y_true_all) & np.isfinite(y_prob)
        yt, yp = y_true_all[valid], y_prob[valid]
        pred = (yp >= threshold).astype(int)
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        tp = int(((pred == 1) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        out[col] = {"fpr": fp / n_neg if n_neg else np.nan,
                    "fnr": fn / n_pos if n_pos else np.nan,
                    "tp": tp, "fp": fp, "fn": fn,
                    "n_positive": n_pos, "n_negative": n_neg}
    return out


def augment_results_table_with_rates(rates: dict) -> None:
    """Add FPR/FNR columns to comparison_results.csv after it is written.

    ``create_results_table`` lives in the shared cov2 module and is not
    modified here; its output table is read back and augmented in place.
    """
    path = os.path.join(OUTPUT_DIR, "comparison_results.csv")
    tbl = pd.read_csv(path)
    name2rate = {cov2.MODEL_MAPPING.get(col, col): rates[col] for col in rates}
    tbl["FPR"] = tbl["Model"].map(lambda m: f"{name2rate[m]['fpr']:.4f}")
    tbl["FNR"] = tbl["Model"].map(lambda m: f"{name2rate[m]['fnr']:.4f}")
    tbl.to_csv(path, index=False)
    print(f"  Augmented with FPR/FNR: {path}")
    print(tbl.to_string(index=False))


def run_replicates(positives, negative_pool, model_columns,
                   n_replicates: int) -> pd.DataFrame:
    """Run R independent negative draws (metrics only, no re-plotting).

    Replicate r uses ``random_state = RANDOM_SEED * 10000 + r``
    (r = 0..R-1), independent of and reproducible alongside the seed-123
    representative draw used for the base artifacts.
    """
    n_pos = len(positives)
    rows = []
    for r in range(n_replicates):
        seed = RANDOM_SEED * 10000 + r
        neg_r = negative_pool.sample(n=n_pos, random_state=seed).copy()
        test_r = pd.concat([positives, neg_r], ignore_index=True, sort=False)
        test_r["label"] = pd.to_numeric(test_r["label"], errors="coerce").astype(int)
        for col in ALL_SCORE_COLUMNS:
            test_r[col] = pd.to_numeric(test_r[col], errors="coerce")
        n_nan = int(test_r[ALL_SCORE_COLUMNS].isna().sum().sum())
        if n_nan != 0:
            raise AssertionError(f"replicate {r} (seed={seed}) has {n_nan} NaN scores")
        for col in model_columns:
            test_r[col] = test_r[col].astype(float)
        with contextlib.redirect_stdout(io.StringIO()):
            res = cov2.evaluate_all_models(test_r, model_columns)
        rates = compute_fpr_fnr(test_r, model_columns)
        for col in model_columns:
            m = res[col]
            rows.append({"replicate": r, "seed": seed,
                         "model": cov2.MODEL_MAPPING.get(col, col), "model_column": col,
                         "n_positive": n_pos, "n_negative": len(neg_r),
                         "auc": m["auc"], "ap": m["ap"], "accuracy": m["accuracy"],
                         "precision": m["precision"], "recall": m["recall"],
                         "f1": m["f1"],
                         "fpr": rates[col]["fpr"], "fnr": rates[col]["fnr"]})
        if (r + 1) % 10 == 0 or r == 0:
            print(f"  replicate {r + 1}/{n_replicates} done (seed={seed})")
    rep = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "metrics_replicates.csv")
    rep.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(rep)} rows = {n_replicates} replicates x "
          f"{len(model_columns)} models)")
    return rep


def summarize_replicates(rep: pd.DataFrame) -> pd.DataFrame:
    """Per-model and per-metric mean/sd/95% CI (normal approximation)."""
    metrics = ["auc", "ap", "accuracy", "precision", "recall", "f1", "fpr", "fnr"]
    rows = []
    for model, group in rep.groupby("model", sort=False):
        for m in metrics:
            x = group[m].to_numpy(dtype=float)
            sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            ci = 1.96 * sd / np.sqrt(len(x))
            rows.append({"model": model, "metric": m, "n_replicates": len(x),
                         "mean": float(x.mean()), "sd": sd,
                         "ci95_lo": float(x.mean() - ci), "ci95_hi": float(x.mean() + ci),
                         "ci_method": "normal approximation: mean +/- 1.96*sd/sqrt(R)"})
    summary = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "metrics_replicates_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")
    auroc = summary[summary["metric"] == "auc"].sort_values("mean", ascending=False)
    print("\n[REPLICATES] AUROC across negative replicates (mean +/- sd):")
    for _, r in auroc.iterrows():
        print(f"  {r['model']:22s} {r['mean']:.4f} +/- {r['sd']:.4f} "
              f"(95%CI {r['ci95_lo']:.4f}-{r['ci95_hi']:.4f})")
    # FNR depends only on the fixed positive set, so it must be constant
    # across replicates (sd ~ 0).
    fnr = summary[summary["metric"] == "fnr"]
    max_fnr_sd = float(fnr["sd"].max())
    print(f"\n[REPLICATES] FNR sd across replicates (must be ~0): max={max_fnr_sd:.3e}")
    if max_fnr_sd >= 1e-9:
        raise AssertionError(f"FNR varies across replicates (max sd={max_fnr_sd}); "
                             "positives must be fixed")
    fpr = summary[summary["metric"] == "fpr"].set_index("model")
    fnr = fnr.set_index("model")
    print("\n[REPLICATES] FNR (constant) and FPR (mean +/- sd) by model:")
    for m in auroc["model"]:
        print(f"  {m:22s} FNR={fnr.loc[m, 'mean']:.4f}  "
              f"FPR={fpr.loc[m, 'mean']:.4f} +/- {fpr.loc[m, 'sd']:.4f}")
    return summary


def plot_auroc_replicates(rep: pd.DataFrame) -> None:
    """AUROC distribution across replicates for the 7 compared models.

    Box plots with jittered replicate points, 60 mm width, editable Arial
    text, and the same composite model labels as the probability panel.
    """
    order = (rep.groupby("model")["auc"].mean().sort_values(ascending=False)
             .index.tolist())
    data = [rep.loc[rep["model"] == m, "auc"].to_numpy(dtype=float) for m in order]
    n_rep = rep["replicate"].nunique()

    # Height follows the reserved-space rule of the probability panel so the
    # steep 55-degree labels stay fully inside the canvas.
    fig = plt.figure(figsize=cov2.figure_size_from_cm_raw(6.0, 7.2))
    ax = fig.add_subplot(1, 1, 1)
    cov2.style_nature_axes(ax, x_minor=False, y_minor=True)
    positions = np.arange(1.0, len(order) + 1.0)
    bp = ax.boxplot(data, positions=positions, widths=0.55, showfliers=False,
                    patch_artist=True, medianprops=dict(color="black", linewidth=0.8),
                    boxprops=dict(linewidth=0.6), whiskerprops=dict(linewidth=0.6),
                    capprops=dict(linewidth=0.6))
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(cov2.model_color(m))
        patch.set_alpha(0.55)
    rng = np.random.default_rng(123)
    for pos, vals in zip(positions, data):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals, s=1.2, color="#3f3f3f",
                   alpha=0.35, edgecolors="none", linewidths=0, zorder=4)
    ax.axhline(y=0.5, color=cov2.REFERENCE_COLOR, linestyle="--",
               linewidth=cov2.REFERENCE_LINEWIDTH, alpha=0.55)
    ax.set_xticks(positions)
    ax.set_xlabel("")
    ax.set_ylabel("AUROC", fontsize=7)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(f"Post-2018 novel AUROC\n({n_rep} negative replicates)", fontsize=7)
    ax.grid(axis="y", alpha=cov2.GRID_ALPHA, linestyle="--",
            linewidth=cov2.GRID_LINEWIDTH)
    fig.subplots_adjust(left=0.18, right=0.99, top=0.90, bottom=0.34)
    # Composite model labels matching the probability panel (BERT-infect
    # subscript suffixes, 55-degree anchored orientation).
    apply_boxplot_xticklabels(ax, order, positions)
    out_path = os.path.join(OUTPUT_DIR, "auroc_replicates_distribution.png")
    cov2.save_plot_with_pdf(fig, out_path)
    plt.close(fig)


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
    model is tested with a two-sided independent-sample Mann-Whitney U test.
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
    # Compact single-panel figure: the 7 compared models share one axis with
    # two probability groups each.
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
    # The literal "CoV2-related" prefix above is rewritten at runtime by
    # install_post2018_title_patch(); keep the shared literal so the patched
    # methods match it exactly.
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
    parser = argparse.ArgumentParser(
        description="Post-2018 novel positives vs clear-negative comparison")
    parser.add_argument("--replicates", type=int, default=1,
                        help="negative-sampling replicates; 1 = legacy single run "
                             "(seed 123), R>1 adds R independent draws with seeds "
                             "123*10000+r and metrics-only evaluation")
    args = parser.parse_args()
    if args.replicates < 1:
        raise ValueError("--replicates must be >= 1")

    required = {
        "all_future_predictions.csv (bundled common subset)": COMMON_SUBSET_CSV,
        "post2018_species_table.csv (bundled)": SPECIES_TABLE_CSV,
        "000_supplementary_table_2.txt (BERT-infect supplement)": METADATA_PATH,
        "000_supplementary_table_4.txt (BERT-infect supplement)": SARS_META_TABLE4_PATH,
    }
    missing = [name for name, path in required.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing input files: " + ", ".join(missing) + ". The bundled tables "
            "(all_future_predictions.csv, post2018_species_table.csv) live under "
            "EVHOST_DATA_ROOT and the BERT-infect supplementary tables under "
            "EVHOST_DATA_ROOT/bert_infect_dataset/ as documented in data/README.md.")

    print("=" * 80)
    print("Post-2018 Novel Positive vs Clear-Negative Future Model Comparison")
    print(f"(replicates = {args.replicates})")
    print("=" * 80)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Make any internal output references from imported plotting utilities
    # point to this run's directory.
    cov2.OUTPUT_DIR = OUTPUT_DIR

    groups, member_map = load_truly_post2018_groups()
    common_df = build_common_species_groups()
    positives = load_post2018_positive_pool(common_df, groups, member_map)

    metadata_df = read_metadata(METADATA_PATH)
    if os.path.exists(VHDB_TSV):
        print("\n[LOAD] Loading VHDB for negative-sample validation...")
        vhdb_indexes = load_vhdb(VHDB_TSV)
        candidates = build_clear_negative_candidates(metadata_df, vhdb_indexes)
        negative_definition = "metadata(no-human-label) + VHDB(no human host)"
    else:
        print(f"\n[LOAD] VHDB not available ({VHDB_TSV}); "
              "falling back to metadata-only clear-negative definition.")
        candidates = metadata_only_clear_negative_candidates(metadata_df)
        negative_definition = "metadata only (VHDB unavailable)"
    candidates.to_csv(
        os.path.join(OUTPUT_DIR, "clear_negative_future_candidate_metadata.csv"),
        index=False)
    print(f"  Negative definition: {negative_definition}")

    negative_pool = load_clear_negative_pool_from_common(common_df, candidates)
    negatives = sample_negatives(negative_pool, len(positives), RANDOM_SEED)

    test_df = pd.concat([positives, negatives], ignore_index=True, sort=False)
    test_df["label"] = pd.to_numeric(test_df["label"], errors="coerce").astype(int)

    # Zero-NaN check across the 8 score columns for both sample groups.
    for col in ALL_SCORE_COLUMNS:
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce")
    nan_by_group = test_df.groupby("test_group")[ALL_SCORE_COLUMNS].apply(
        lambda g: int(g.isna().sum().sum()))
    print("\n[CHECK] NaN count across all 8 score columns by group:")
    print(nan_by_group.to_string())
    if int(nan_by_group.sum()) != 0:
        raise AssertionError("Model score columns contain NaN in the final test set")

    print("\n[DATASET] Final test set")
    print(f"  Total samples: {len(test_df)}")
    print(f"  Positives: {(test_df['label'] == 1).sum()}")
    print(f"  Negatives: {(test_df['label'] == 0).sum()}")

    save_selected_dataset(test_df, positives, negatives)

    model_columns = coerce_model_prediction_columns(test_df)
    print(f"\n[EVAL] Model columns: {model_columns}")
    if not model_columns:
        raise RuntimeError("No model prediction columns found in the final test set.")

    # Install the title patch before the 60 mm layout monkeypatches so the
    # wrappers capture the already-patched title methods.
    install_post2018_title_patch()
    configure_fixed_plot_width()

    results = cov2.evaluate_all_models(test_df, model_columns)
    cov2.plot_metrics_comparison(results, os.path.join(OUTPUT_DIR, "metrics_comparison.png"))
    cov2.plot_roc_curves(test_df, model_columns, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    cov2.plot_pr_curves(test_df, model_columns, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    plot_probability_boxplot_with_significance(
        test_df, model_columns, os.path.join(OUTPUT_DIR, "probability_distributions.png"))
    cov2.plot_score_gap_comparison(
        test_df, model_columns, os.path.join(OUTPUT_DIR, "score_gap_comparison.png"))
    cov2.plot_calibration_comparison(
        test_df, model_columns, os.path.join(OUTPUT_DIR, "calibration_curves.png"))
    cov2.create_results_table(results, os.path.join(OUTPUT_DIR, "comparison_results.csv"))

    # FPR/FNR are counted directly from the score columns (precision cannot
    # be inverted to FP when TP = 0) and merged into comparison_results.csv.
    # The former R = 1 reference-value cross-check was dropped together with
    # the literature-confirmed-only positive set: those manually verified
    # values are obsolete for the current 7-taxon curated set.
    rates = compute_fpr_fnr(test_df, model_columns)
    augment_results_table_with_rates(rates)

    compare_with_sarbecovirus(results, model_columns)

    if args.replicates > 1:
        print(f"\n[REPLICATES] {args.replicates} independent negative samplings "
              f"(seeds {RANDOM_SEED}*10000+r, metrics only)...")
        rep = run_replicates(positives, negative_pool, model_columns, args.replicates)
        # Naming consistency: the replicates long table and
        # comparison_results.csv must use the same plain-text display names
        # (mathtext names only appear inside figures, never in CSVs).
        tbl_models = set(pd.read_csv(
            os.path.join(OUTPUT_DIR, "comparison_results.csv"))["Model"])
        if set(rep["model"]) != tbl_models:
            raise AssertionError(
                f"model naming mismatch: {set(rep['model'])} vs {tbl_models}")
        summarize_replicates(rep)
        plot_auroc_replicates(rep)

    print("\n" + "=" * 80)
    print("Comparison completed!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
