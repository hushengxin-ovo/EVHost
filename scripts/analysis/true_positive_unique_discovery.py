# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


Unique TP Discovery: species correctly predicted as human-infecting
that only our model (or each model) identified.

For each model, find TP species (label=1, pred=1), then compute
which species are uniquely discovered by that model alone.

Inputs:
  - all_future_data_compare.xlsx (baseline predictions)
  - all_future_predictions.csv   (our predictions)
  - 000_supplementary_table_2.txt (metadata for species names)

Outputs:
  unique_tp_discovery_summary.csv
  unique_tp_species_upset.png/.pdf
  unique_tp_species_upset_summary.csv
  unique_tp_species_EVHost.csv (and per other model if any)
Figures generated:
  - unique_tp_species_upset.png/.pdf
  - evhost_unique_tp_species_heatmap.png/.pdf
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
# 1. Identify true-positive species for EVHost and each baseline.
# 2. Compute species uniquely detected by each model.
# 3. Save discovery tables, heatmaps, and upset-style summaries.


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from evhost import common_subset
from evhost.plotting import figure_size_from_cm_raw, save_figure_with_pdf

# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
EXCEL_PATH = (
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/all_future_data_compare.xlsx")
)
OUR_RESULTS_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/all_future_predictions.csv")
)
OUR_SARS_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/sars_cov_2_predictions.csv")
)
OUR_FLU_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/influenza_predictions.csv")
)
METADATA_PATH = (
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
)
SARS_META_PATH = (
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
)
FLU_META_PATH = (
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")
)
OUTPUT_DIR = (
    os.path.join(CONFIG["data_root"], "compare_results/false_positive_analysis/tp_unique_discovery")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Evaluation thresholds and model display mappings used in comparison figures.
THRESHOLD = 0.5
MODEL_ORDER = ['EVHost', r'BERT-infect $_{\mathrm{DNABERT}}$', r'BERT-infect $_{\mathrm{VIBE}}$', 'DeePac_vir', 'zoonotic rank', 'BLASTN', 'kNN']
MODEL_DISPLAY_LABELS = {
    'EVHost': 'EVHost',
    r'BERT-infect $_{\mathrm{DNABERT}}$': 'BERT-infect DNABERT',
    r'BERT-infect $_{\mathrm{VIBE}}$': 'BERT-infect VIBE',
    'DeePac_vir': 'DeePac_vir',
    'zoonotic rank': 'zoonotic rank',
    'BLASTN': 'BLASTN',
    'kNN': 'kNN',
}
# Publication figure style settings.
FONT_PRIMARY = 'Arial'
FONT_FALLBACKS = [FONT_PRIMARY]
BASE_FONT_SIZE = 7
TICK_FONT_SIZE = 7
AXIS_LABEL_SIZE = 7
TITLE_FONT_SIZE = 7
ANNOTATION_FONT_SIZE = 7
HEATMAP_ANNOTATION_FONT_SIZE = 6
SUBSCRIPT_FONT_SIZE = 5
SUBSCRIPT_FONT_SCALE = SUBSCRIPT_FONT_SIZE / TICK_FONT_SIZE
AXIS_LINEWIDTH = 0.5
MAJOR_TICK_WIDTH = 0.5
MAJOR_TICK_LENGTH = 2.0
SAVE_PAD_INCH = 0.02
FIGURE_DPI = 300
PUBLICATION_DPI = 600
TEXT_COLOR = '#000000'
EVHOST_COLOR = '#0072B2'
BASELINE_COLOR = '#8d99ae'
GRID_COLOR = '#d9dde3'
LIGHT_GRID_COLOR = '#edf0f4'
TARGET_CANVAS_WIDTH_CM = 17.0
INTER_PANEL_GAP_CM = 0.6
HEATMAP_PANEL_WIDTH_CM = 7.35
UPSET_PANEL_WIDTH_CM = TARGET_CANVAS_WIDTH_CM - INTER_PANEL_GAP_CM - HEATMAP_PANEL_WIDTH_CM
TP_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    'tp_detection_rate',
    ['#ffffff', '#e8f1f7', '#c7dceb', '#7faed0', EVHOST_COLOR],
)

SUBSCRIPT_LABELS = {
    'BERT-infect DNABERT': ('BERT-infect', 'DNABERT'),
    'BERT-infect VIBE': ('BERT-infect', 'VIBE'),
}

plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': FONT_PRIMARY,
    'font.sans-serif': FONT_FALLBACKS,
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': AXIS_LABEL_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
    'xtick.labelsize': TICK_FONT_SIZE,
    'ytick.labelsize': TICK_FONT_SIZE,
    'axes.linewidth': AXIS_LINEWIDTH,
    'xtick.major.width': MAJOR_TICK_WIDTH,
    'ytick.major.width': MAJOR_TICK_WIDTH,
    'xtick.major.size': MAJOR_TICK_LENGTH,
    'ytick.major.size': MAJOR_TICK_LENGTH,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': SAVE_PAD_INCH,
    'text.color': TEXT_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'axes.titlecolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR,
})


# Exact figure size from cm step used by this workflow.
def exact_figure_size_from_cm(width_cm, height_cm):
    return figure_size_from_cm_raw(width_cm, height_cm)


# Model display label step used by this workflow.
def model_display_label(model):
    return MODEL_DISPLAY_LABELS.get(model, model)


# One species is recorded under two names in the source metadata. Collapse the
# deprecated taxon label onto the display name used in the paper, so the
# species-level denominator (209) and the EVHost-unique set (12) match the
# published Figure 2d/2f. Applied at every species-matching call site.
SPECIES_ALIASES = {'Orthoflavivirus japonicum': 'Japanese encephalitis virus'}


# Normalize species names used for cross-model species matching.
def normalize_species_name(species):
    """Normalize species names used for cross-model species matching."""
    text = str(species).strip()
    if not text or text == 'nan':
        return ''
    if text.lower().startswith('influenza a virus'):
        return 'Influenza A virus'
    return SPECIES_ALIASES.get(text, text)


# Split subscript label step used by this workflow.
def split_subscript_label(label):
    if not isinstance(label, str):
        return None
    for full_label, parts in SUBSCRIPT_LABELS.items():
        if label == full_label:
            return parts[0], parts[1], ''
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
    fontsize=BASE_FONT_SIZE,
    color=TEXT_COLOR,
    fontweight='normal',
    ha='center',
    va='center',
    rotation=0,
    clip_on=False,
    subscript_scale=SUBSCRIPT_FONT_SCALE,
    subscript_drop_scale=0.30,
    tail_gap_scale=0.18,
):
    parts = split_subscript_label(label)
    if parts is None:
        return [ax.text(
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
        )]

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
    space_w, _, _ = measure_text_in_points(renderer, fig, ' ', main_fp)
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

    if ha == 'center':
        anchor_x_local = (x_min + x_max) / 2.0
    elif ha == 'right':
        anchor_x_local = x_max
    else:
        anchor_x_local = x_min

    if va == 'top':
        anchor_y_local = y_max
    elif va == 'bottom':
        anchor_y_local = y_min
    elif va in {'baseline', 'center_baseline'}:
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
            units='points',
        )
        artists.append(ax.text(
            x,
            y,
            text_value,
            transform=text_transform,
            fontsize=size,
            color=color,
            fontweight=fontweight,
            ha='left',
            va='baseline',
            rotation=rotation,
            clip_on=clip_on,
        ))

    return artists


# Apply editable yticklabels step used by this workflow.
def apply_editable_yticklabels(ax, labels, *, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR, x=-0.012):
    ax.set_yticklabels([])
    for tick_y, label in zip(ax.get_yticks(), labels):
        draw_editable_subscript_text(
            ax,
            x,
            tick_y,
            label,
            transform=ax.get_yaxis_transform(),
            fontsize=fontsize,
            color=color,
            ha='right',
            va='center',
            rotation=0,
            clip_on=False,
        )


# Apply editable xticklabels step used by this workflow.
def apply_editable_xticklabels(
    ax,
    labels,
    *,
    fontsize=TICK_FONT_SIZE,
    rotation=0,
    color=TEXT_COLOR,
    y=-0.052,
    ha='right',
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
            va='top',
            rotation=rotation,
            clip_on=False,
        )


# Style clean axis step used by this workflow.
def style_clean_axis(ax, show_left=False, show_bottom=False):
    ax.set_facecolor('#ffffff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(show_left)
    ax.spines['bottom'].set_visible(show_bottom)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)
        spine.set_color(TEXT_COLOR)


# For each model, get the set of species where label=1 and pred=1 (TP).
def compute_tp_species():
    """
    For each model, get the set of species where label=1 and pred=1 (TP).
    Baseline from Excel, ours from predictions + metadata.
    Returns {model_display: set_of_species}.
    """
    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0)
    excel_df['label'] = pd.to_numeric(excel_df.get('label'), errors='coerce')
    sp_col = next((c for c in ['Species', 'species'] if c in excel_df.columns), None)
    if sp_col:
        excel_df[sp_col] = excel_df[sp_col].map(normalize_species_name)

    baseline_cols = ['dnabert', 'vibe', 'deepac', 'zoonotic_rank', 'blast', 'kNN']
    col_map = {'dnabert': r'BERT-infect $_{\mathrm{DNABERT}}$', 'vibe': r'BERT-infect $_{\mathrm{VIBE}}$', 'deepac': 'DeePac_vir',
               'zoonotic_rank': 'zoonotic rank', 'blast': 'BLASTN', 'kNN': 'kNN'}

    tp_species = {}

    def normalize_species(species_set):
        """Normalize: merge Influenza A subtypes only. Keep SARS strains as-is."""
        normalized = set()
        for sp in species_set:
            s = str(sp).strip()
            if not s or s == 'nan':
                continue
            sl = s.lower()
            if sl.startswith('influenza a virus'):
                normalized.add('Influenza A virus')
            else:
                normalized.add(s)
        return normalized

    # Load our predictions first (needed to filter baseline to same sample set)
    dfs = []
    for p in [OUR_RESULTS_PATH, OUR_SARS_PATH, OUR_FLU_PATH]:
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    our_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    our_df['ID'] = our_df['ID'].astype(str).str.strip()
    our_df['base_id'] = our_df['ID'].str.split('.').str[0]
    our_df = our_df.drop_duplicates(subset='ID', keep='first')
    # Build ID set with both full ID and base_id (without version)
    our_ids = set(our_df['ID'].tolist()) | set(our_df['base_id'].tolist())
    print(f'  Our predictions: {len(our_df)} samples, unique IDs: {len(our_ids)}')

    # Restrict every model to the common comparable subset: the sequences for
    # which all compared models produced a score. The frame is anchored on our
    # predictions because the comparison table carries duplicated rows.
    canonical = common_subset.build_common_subset(
        our_df=our_df, excel_df=excel_df, binary_df=None, id_column='ID')
    canonical_keep = common_subset.common_mask(
        canonical, ['dnabert', 'vibe', 'deepac', 'zoonotic_rank', 'blast', 'kNN',
                    'BioMLP_Fusion'])
    canonical_ids = set(canonical.loc[canonical_keep, 'virus_ID'].astype(str))
    canonical_base = {v.split('.')[0] for v in canonical_ids}
    print(f'  Common comparable subset: {len(canonical_ids)} sequences')

    # Replace SARS-related species in Excel with lineage from SARS metadata
    # so baseline models use the same naming as our model
    sars_meta = pd.read_csv(SARS_META_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    if 'Accession' in sars_meta.columns:
        sars_meta = sars_meta.rename(columns={'Accession': 'ID'})
    sars_meta['ID'] = sars_meta['ID'].astype(str).str.strip()
    sars_meta['base_id'] = sars_meta['ID'].str.split('.').str[0]
    lineage_col = 'emerging_lineage' if 'emerging_lineage' in sars_meta.columns else None

    if lineage_col and sp_col:
        # Build refseq.id -> lineage map
        sars_acc_to_lineage = {}
        for _, r in sars_meta.iterrows():
            lin = str(r.get(lineage_col, '')).strip()
            label = 'SARS-CoV-2'
            sars_acc_to_lineage[str(r['ID'])] = label
            sars_acc_to_lineage[str(r['base_id'])] = label

        # Apply to Excel using refseq.id
        excel_refseq_col = 'refseq.id' if 'refseq.id' in excel_df.columns else None
        if excel_refseq_col:
            for idx in excel_df.index:
                rid = str(excel_df.at[idx, excel_refseq_col]).strip()
                rbid = rid.split('.')[0]
                replacement = sars_acc_to_lineage.get(rid) or sars_acc_to_lineage.get(rbid)
                if replacement:
                    excel_df.at[idx, sp_col] = replacement

    # Baseline models - filter Excel to only future samples (matching our CSV IDs via refseq.id)
    if sp_col:
        excel_refseq_col = 'refseq.id' if 'refseq.id' in excel_df.columns else None
        if excel_refseq_col:
            excel_df['_rid'] = excel_df[excel_refseq_col].astype(str).str.strip()
            excel_df['_rbid'] = excel_df['_rid'].str.split('.').str[0].str.strip()
            # Also try virus_ID for SARS/Influenza samples
            excel_vid_col = 'virus_ID' if 'virus_ID' in excel_df.columns else None
            future_mask = excel_df['_rid'].isin(our_ids) | excel_df['_rbid'].isin(our_ids)
            if excel_vid_col:
                excel_df['_vid'] = excel_df[excel_vid_col].astype(str).str.strip()
                excel_df['_vbid'] = excel_df['_vid'].str.split('.').str[0].str.strip()
                future_mask = future_mask | excel_df['_vid'].isin(our_ids) | excel_df['_vbid'].isin(our_ids)
            n_rid = (excel_df['_rid'].isin(our_ids) | excel_df['_rbid'].isin(our_ids)).sum()
            print(f'  Match by refseq.id: {n_rid}, total with virus_ID fallback: {future_mask.sum()}')
        else:
            # Fallback to virus_ID
            excel_id_col = 'virus_ID' if 'virus_ID' in excel_df.columns else excel_df.columns[0]
            excel_df['_eid'] = excel_df[excel_id_col].astype(str).str.strip()
            excel_df['_ebid'] = excel_df['_eid'].str.split('.').str[0]
            future_mask = excel_df['_eid'].isin(our_ids) | excel_df['_ebid'].isin(our_ids)

        print(f'  Excel rows matching our future IDs: {future_mask.sum()}/{len(excel_df)}')

        # Keep only the sequences that belong to the common comparable subset.
        _canonical = excel_df['_rbid'].isin(canonical_base)
        if '_vbid' in excel_df.columns:
            _canonical = _canonical | excel_df['_vbid'].isin(canonical_base)
        future_mask = future_mask & _canonical

        # The comparison table repeats some accessions across rows; count each
        # sequence once so that per-model sample totals are comparable.
        _row_key = excel_df['_rbid'].astype(str)
        if '_vbid' in excel_df.columns:
            _row_key = _row_key.where(_row_key.str.len() > 0, excel_df['_vbid'].astype(str))
        _duplicate = _row_key.where(future_mask).duplicated(keep='first')
        future_mask = future_mask & ~_duplicate
        print(f'  Rows inside the common comparable subset: {future_mask.sum()}')

        for mc in baseline_cols:
            display = col_map.get(mc, mc)
            if mc not in excel_df.columns:
                tp_species[display] = set()
                continue
            prob = pd.to_numeric(excel_df[mc], errors='coerce')
            valid = ~prob.isna()
            pred = (prob >= THRESHOLD).astype(int)
            tp_mask = valid & (excel_df['label'] == 1) & (pred == 1) & future_mask
            tp_all = valid & (excel_df['label'] == 1) & (pred == 1)  # without filter
            species = set(excel_df.loc[tp_mask, sp_col].astype(str).str.strip().unique())
            species_all = set(excel_df.loc[tp_all, sp_col].astype(str).str.strip().unique())
            tp_species[display] = normalize_species(species)
            # Store TP sample count for summary
            tp_species[f'_samples_{display}'] = int(tp_mask.sum())
            print(f'  {display}: TP species (filtered)={len(species)}, '
                  f'TP samples (filtered)={tp_mask.sum()}')

    # Match species from Excel using refseq.id (most accurate ID column)
    excel_refseq = 'refseq.id' if 'refseq.id' in excel_df.columns else None
    id_to_species = {}
    if sp_col and excel_refseq:
        for _, r in excel_df.iterrows():
            sp_val = str(r.get(sp_col, '')).strip()
            if not sp_val or sp_val == 'nan':
                continue
            # refseq.id (primary)
            rid = str(r[excel_refseq]).strip()
            if rid and rid != 'nan':
                id_to_species[rid] = sp_val
                base = rid.split('.')[0].strip()
                if base:
                    id_to_species[base] = sp_val
            # virus_ID (fallback for SARS/Influenza)
            vid_col = 'virus_ID' if 'virus_ID' in excel_df.columns else None
            if vid_col:
                vid = str(r.get(vid_col, '')).strip()
                if vid and vid != 'nan' and vid not in id_to_species:
                    id_to_species[vid] = sp_val
                    vbase = vid.split('.')[0].strip()
                    if vbase and vbase not in id_to_species:
                        id_to_species[vbase] = sp_val

    # Map species to our predictions
    our_df['Species'] = our_df['ID'].map(id_to_species)
    # Fallback: try base_id
    unmapped = our_df['Species'].isna()
    our_df.loc[unmapped, 'Species'] = our_df.loc[unmapped, 'base_id'].map(id_to_species)

    # For remaining unmatched, try metadata files
    still_unmapped = our_df['Species'].isna()
    if still_unmapped.sum() > 0:
        all_meta = []
        for mpath in [METADATA_PATH, SARS_META_PATH, FLU_META_PATH]:
            if not os.path.exists(mpath):
                continue
            mdf = pd.read_csv(mpath, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
            if 'Accession' in mdf.columns:
                mdf = mdf.rename(columns={'Accession': 'ID'})
            if 'Species' not in mdf.columns:
                for alt in ['Organism_Name', 'name', 'species', 'organism_name']:
                    if alt in mdf.columns:
                        mdf['Species'] = mdf[alt]
                        break
            if 'ID' in mdf.columns and 'Species' in mdf.columns:
                mdf['ID'] = mdf['ID'].astype(str).str.strip()
                mdf['base_id'] = mdf['ID'].str.split('.').str[0]
                all_meta.append(mdf[['ID', 'base_id', 'Species']].drop_duplicates())
        if all_meta:
            meta_combined = pd.concat(all_meta, ignore_index=True)
            meta_id_map = dict(zip(meta_combined['ID'], meta_combined['Species']))
            meta_bid_map = dict(zip(meta_combined['base_id'], meta_combined['Species']))
            our_df.loc[still_unmapped, 'Species'] = our_df.loc[still_unmapped, 'ID'].map(meta_id_map)
            still2 = our_df['Species'].isna()
            our_df.loc[still2, 'Species'] = our_df.loc[still2, 'base_id'].map(meta_bid_map)

    # Normalize Influenza A subtypes
    flu_mask = our_df['Species'].astype(str).str.lower().str.startswith('influenza a virus')
    our_df.loc[flu_mask, 'Species'] = 'Influenza A virus'

    # Normalize SARS-CoV-2 related names (strain names -> unified species)
    sars_patterns = ['sars-cov-2', 'severe acute respiratory syndrome coronavirus 2',
                     'hcov-19', 'betacoronavirus/']
    sars_mask = our_df['Species'].astype(str).str.lower().apply(
        lambda s: any(p in s for p in sars_patterns)
    )
    # Also catch strain-like names: contain "/" and year-like patterns (e.g. ARG/xxx/2021)
    strain_mask = (our_df['Species'].astype(str).str.contains(r'/\d{4}$', regex=True, na=False) &
                   ~our_df['Species'].astype(str).str.lower().str.contains('virus', na=False))
    our_df.loc[sars_mask | strain_mask, 'Species'] = 'Severe acute respiratory syndrome-related coronavirus'

    # For species that are accession IDs or strain names, replace with
    # emerging_lineage from SARS metadata
    import re as _re
    accession_pat = _re.compile(r'^[A-Z]{2}\d{6,8}(\.\d+)?$')
    strain_pat = _re.compile(r'.*/\d{2,4}$')

    sars_meta = pd.read_csv(SARS_META_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    if 'Accession' in sars_meta.columns:
        sars_meta = sars_meta.rename(columns={'Accession': 'ID'})
    sars_meta['ID'] = sars_meta['ID'].astype(str).str.strip()
    sars_meta['base_id'] = sars_meta['ID'].str.split('.').str[0]
    lineage_col = 'emerging_lineage' if 'emerging_lineage' in sars_meta.columns else None
    organism_col = 'Organism_Name' if 'Organism_Name' in sars_meta.columns else None

    if lineage_col:
        acc_to_lineage = {}
        for _, r in sars_meta.iterrows():
            label = 'SARS-CoV-2'
            acc_to_lineage[str(r['ID'])] = label
            acc_to_lineage[str(r['base_id'])] = label

        # Replace species for all samples that exist in SARS metadata
        # (not just accession IDs, also formal species names like
        # "Severe acute respiratory syndrome-related coronavirus")
        for idx in our_df.index:
            bid = our_df.at[idx, 'base_id']
            sid = our_df.at[idx, 'ID']
            replacement = acc_to_lineage.get(sid) or acc_to_lineage.get(bid)
            if replacement:
                our_df.at[idx, 'Species'] = replacement

    our_df['label'] = pd.to_numeric(our_df['true_label'], errors='coerce')
    our_df['pred_int'] = our_df['pred'].astype(int)
    # Only use samples that exist in Excel (shared set with baseline models)
    in_excel = (our_df['ID'].isin(id_to_species) | our_df['base_id'].isin(id_to_species))
    in_excel = in_excel & our_df['base_id'].isin(canonical_base)
    # Debug: check MN908947
    mn_rows = our_df[our_df['base_id'] == 'MN908947']
    if len(mn_rows) > 0:
        for _, r in mn_rows.iterrows():
            print(f'  Debug MN908947: ID={r["ID"]}, base_id={r["base_id"]}, '
                  f'Species={r.get("Species","?")}, in_excel={r["ID"] in id_to_species or r["base_id"] in id_to_species}, '
                  f'label={r.get("true_label","?")}, pred={r.get("pred","?")}')
    matched = our_df['Species'].notna() & (our_df['Species'].astype(str) != 'nan')
    tp_mask = (our_df['label'] == 1) & (our_df['pred_int'] == 1) & in_excel & matched
    print(f'  Our model: {len(our_df)} samples, in shared set: {in_excel.sum()}, '
          f'TP in shared set: {tp_mask.sum()}')
    tp_species['EVHost'] = normalize_species(
        set(our_df.loc[tp_mask, 'Species'].astype(str).str.strip().unique())
    )
    tp_species['_samples_EVHost'] = int(tp_mask.sum())

    return tp_species


# Map full and version-stripped IDs from Excel rows to normalized species names.
def build_id_to_species_map(excel_df, sp_col):
    """Map full and version-stripped IDs from Excel rows to normalized species names."""
    id_to_species = {}
    if not sp_col:
        return id_to_species

    excel_refseq = 'refseq.id' if 'refseq.id' in excel_df.columns else None
    id_columns = [col for col in [excel_refseq, 'virus_ID'] if col and col in excel_df.columns]
    for _, row in excel_df.iterrows():
        species = normalize_species_name(row.get(sp_col, ''))
        if not species:
            continue
        for id_col in id_columns:
            accession = str(row.get(id_col, '')).strip()
            if not accession or accession == 'nan':
                continue
            id_to_species[accession] = species
            base_id = accession.split('.')[0].strip()
            if base_id:
                id_to_species[base_id] = species
    return id_to_species


# Use a common SARS-CoV-2 species label for rows found in SARS metadata.
def replace_sars_species_with_common_label(excel_df, sp_col):
    """Use a common SARS-CoV-2 species label for rows found in SARS metadata."""
    if not sp_col or not os.path.exists(SARS_META_PATH):
        return excel_df

    try:
        sars_meta = pd.read_csv(SARS_META_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    except Exception as exc:
        print(f'  Warning: could not read SARS metadata for heatmap species labels: {exc}')
        return excel_df

    if 'Accession' in sars_meta.columns:
        sars_meta = sars_meta.rename(columns={'Accession': 'ID'})
    if 'ID' not in sars_meta.columns:
        return excel_df

    sars_meta['ID'] = sars_meta['ID'].astype(str).str.strip()
    sars_ids = set(sars_meta['ID'])
    sars_ids |= set(sars_meta['ID'].str.split('.').str[0])

    for id_col in ['refseq.id', 'virus_ID']:
        if id_col not in excel_df.columns:
            continue
        full_id = excel_df[id_col].astype(str).str.strip()
        base_id = full_id.str.split('.').str[0].str.strip()
        sars_mask = full_id.isin(sars_ids) | base_id.isin(sars_ids)
        excel_df.loc[sars_mask, sp_col] = 'SARS-CoV-2'

    return excel_df


# Load our prediction table step used by this workflow.
def load_our_prediction_table():
    dfs = []
    for path in [OUR_RESULTS_PATH, OUR_SARS_PATH, OUR_FLU_PATH]:
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
    if not dfs:
        return pd.DataFrame()

    our_df = pd.concat(dfs, ignore_index=True)
    if 'ID' not in our_df.columns:
        return pd.DataFrame()
    our_df['ID'] = our_df['ID'].astype(str).str.strip()
    our_df['base_id'] = our_df['ID'].str.split('.').str[0]
    return our_df.drop_duplicates(subset='ID', keep='first')


# Find Excel rows represented in the future prediction CSV files.
def build_future_mask(excel_df, our_ids):
    """Find Excel rows represented in the future prediction CSV files."""
    if not our_ids:
        return pd.Series(False, index=excel_df.index)

    future_mask = pd.Series(False, index=excel_df.index)
    for id_col in ['refseq.id', 'virus_ID']:
        if id_col not in excel_df.columns:
            continue
        full_id = excel_df[id_col].astype(str).str.strip()
        base_id = full_id.str.split('.').str[0].str.strip()
        future_mask = future_mask | full_id.isin(our_ids) | base_id.isin(our_ids)
    if not future_mask.any():
        first_col = excel_df.columns[0]
        full_id = excel_df[first_col].astype(str).str.strip()
        base_id = full_id.str.split('.').str[0].str.strip()
        future_mask = full_id.isin(our_ids) | base_id.isin(our_ids)
    return future_mask


# Build per-species TP detection rates for EVHost-unique TP species.
def build_evhost_unique_tp_detection_summary(unique_species, models):
    """
    Build per-species TP detection rates for EVHost-unique TP species.

    Each cell reports true-positive samples / labeled-positive samples for
    that species and model. The denominator is model-specific because some
    baseline columns can have missing predictions for a species.
    """
    target_species = [normalize_species_name(species) for species in unique_species]
    target_species = sorted({species for species in target_species if species})
    if not target_species:
        return pd.DataFrame()

    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0)
    excel_df['label'] = pd.to_numeric(excel_df.get('label'), errors='coerce')
    sp_col = next((col for col in ['Species', 'species'] if col in excel_df.columns), None)
    if not sp_col:
        print('  No Species column found; skipping EVHost-unique TP heatmap.')
        return pd.DataFrame()
    excel_df[sp_col] = excel_df[sp_col].map(normalize_species_name)

    our_df = load_our_prediction_table()
    our_ids = set()
    if not our_df.empty:
        our_ids = set(our_df['ID']) | set(our_df['base_id'])

    excel_df = replace_sars_species_with_common_label(excel_df, sp_col)
    excel_df['_species_norm'] = excel_df[sp_col].map(normalize_species_name)
    future_mask = build_future_mask(excel_df, our_ids)
    id_to_species = build_id_to_species_map(excel_df, sp_col)

    baseline_cols = {
        r'BERT-infect $_{\mathrm{DNABERT}}$': 'dnabert',
        r'BERT-infect $_{\mathrm{VIBE}}$': 'vibe',
        'DeePac_vir': 'deepac',
        'zoonotic rank': 'zoonotic_rank',
        'BLASTN': 'blast',
        'kNN': 'kNN',
    }

    rows = []
    for model in models:
        if model == 'EVHost':
            if our_df.empty:
                for species in target_species:
                    rows.append({
                        'species': species,
                        'model': model,
                        'model_display': model_display_label(model),
                        'tp_count': 0,
                        'positive_count': 0,
                        'tp_rate': np.nan,
                        'count_label': '',
                    })
                continue

            model_df = our_df.copy()
            model_df['Species'] = model_df['ID'].map(id_to_species)
            missing_species = model_df['Species'].isna()
            model_df.loc[missing_species, 'Species'] = model_df.loc[missing_species, 'base_id'].map(id_to_species)
            model_df['_species_norm'] = model_df['Species'].map(normalize_species_name)
            model_df['label'] = pd.to_numeric(model_df.get('true_label'), errors='coerce')
            model_df['pred_int'] = pd.to_numeric(model_df.get('pred'), errors='coerce').fillna(0).astype(int)
            model_df['_in_excel'] = model_df['ID'].isin(id_to_species) | model_df['base_id'].isin(id_to_species)

            for species in target_species:
                positive_mask = (
                    model_df['_in_excel']
                    & (model_df['label'] == 1)
                    & (model_df['_species_norm'] == species)
                )
                tp_count = int((positive_mask & (model_df['pred_int'] == 1)).sum())
                positive_count = int(positive_mask.sum())
                rows.append({
                    'species': species,
                    'model': model,
                    'model_display': model_display_label(model),
                    'tp_count': tp_count,
                    'positive_count': positive_count,
                    'tp_rate': tp_count / positive_count if positive_count else np.nan,
                    'count_label': f'{tp_count}/{positive_count}' if positive_count else '',
                })
            continue

        model_col = baseline_cols.get(model)
        if not model_col or model_col not in excel_df.columns:
            for species in target_species:
                rows.append({
                    'species': species,
                    'model': model,
                    'model_display': model_display_label(model),
                    'tp_count': 0,
                    'positive_count': 0,
                    'tp_rate': np.nan,
                    'count_label': '',
                })
            continue

        prob = pd.to_numeric(excel_df[model_col], errors='coerce')
        valid = ~prob.isna()
        pred = (prob >= THRESHOLD).astype(int)
        for species in target_species:
            positive_mask = (
                future_mask
                & valid
                & (excel_df['label'] == 1)
                & (excel_df['_species_norm'] == species)
            )
            tp_count = int((positive_mask & (pred == 1)).sum())
            positive_count = int(positive_mask.sum())
            rows.append({
                'species': species,
                'model': model,
                'model_display': model_display_label(model),
                'tp_count': tp_count,
                'positive_count': positive_count,
                'tp_rate': tp_count / positive_count if positive_count else np.nan,
                'count_label': f'{tp_count}/{positive_count}' if positive_count else '',
            })

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return summary_df

    evhost_counts = (
        summary_df[summary_df['model'] == 'EVHost']
        .set_index('species')[['tp_count', 'positive_count']]
    )
    species_order = sorted(
        target_species,
        key=lambda species: (
            -int(evhost_counts.loc[species, 'tp_count']) if species in evhost_counts.index else 0,
            -int(evhost_counts.loc[species, 'positive_count']) if species in evhost_counts.index else 0,
            species,
        ),
    )
    summary_df['species'] = pd.Categorical(summary_df['species'], categories=species_order, ordered=True)
    summary_df['model'] = pd.Categorical(summary_df['model'], categories=models, ordered=True)
    return summary_df.sort_values(['species', 'model']).reset_index(drop=True)


# Plot EVHost-unique TP species detection rates across models.
def plot_evhost_unique_tp_heatmap(summary_df, models, output_path):
    """Plot EVHost-unique TP species detection rates across models."""
    if summary_df.empty:
        print('  No EVHost-unique TP species available for heatmap.')
        return

    model_labels = [model_display_label(model) for model in models]
    species_order = list(summary_df['species'].cat.categories)

    heatmap_df = (
        summary_df.pivot(index='species', columns='model', values='tp_rate')
        .reindex(index=species_order, columns=models)
    )
    annot_df = (
        summary_df.pivot(index='species', columns='model', values='count_label')
        .reindex(index=species_order, columns=models)
        .fillna('')
    )
    heatmap_values = heatmap_df.to_numpy(dtype=float)
    masked_values = np.ma.masked_invalid(heatmap_values)

    n_species = len(species_order)
    n_models = len(models)
    fig_width_cm = HEATMAP_PANEL_WIDTH_CM
    fig_height_cm = max(5.75, 1.72 + n_species * 0.50)
    fig = plt.figure(
        figsize=exact_figure_size_from_cm(fig_width_cm, fig_height_cm),
        facecolor='#ffffff',
    )
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[2.35, 6.65],
        wspace=0.0,
    )
    ax_labels = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1], sharey=ax_labels)

    cmap = TP_HEATMAP_CMAP.copy()
    cmap.set_bad('#f2f3f5')
    x_edges = np.arange(n_models + 1)
    y_edges = np.arange(n_species + 1)
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        masked_values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        edgecolors='#ffffff',
        linewidth=1.0,
        shading='flat',
        antialiased=False,
    )

    ax.set_xlim(0, n_models)
    ax.set_ylim(n_species, 0)
    ax.set_xticks(np.arange(n_models) + 0.5)
    ax.set_yticks(np.arange(n_species) + 0.5)
    ax.set_yticklabels([])
    apply_editable_xticklabels(
        ax,
        model_labels,
        fontsize=TICK_FONT_SIZE,
        rotation=48,
        color=TEXT_COLOR,
        y=-0.034,
        ha='right',
    )
    ax.tick_params(axis='both', length=0, colors=TEXT_COLOR)
    style_clean_axis(ax, show_left=False, show_bottom=False)

    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(n_species, 0)
    ax_labels.set_xticks([])
    ax_labels.set_yticks(np.arange(n_species) + 0.5)
    ax_labels.set_yticklabels([])
    ax_labels.tick_params(axis='both', length=0, colors=TEXT_COLOR)
    style_clean_axis(ax_labels, show_left=False, show_bottom=False)
    for row_idx, species in enumerate(species_order):
        ax_labels.text(
            1.065,
            row_idx + 0.5,
            species,
            ha='right',
            va='center',
            fontsize=TICK_FONT_SIZE,
            color=TEXT_COLOR,
            clip_on=False,
        )

    for row_idx in range(n_species):
        for col_idx in range(n_models):
            label = annot_df.iloc[row_idx, col_idx]
            if label:
                ax.text(
                    col_idx + 0.5,
                    row_idx + 0.5,
                    label,
                    ha='center',
                    va='center',
                    fontsize=HEATMAP_ANNOTATION_FONT_SIZE,
                    color=TEXT_COLOR,
                    clip_on=False,
                )

    cax = ax.inset_axes([1.001, 0.22, 0.026, 0.48])
    cbar = fig.colorbar(mesh, cax=cax, ticks=[0, 1])
    cbar.set_label('TP detection rate', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    cbar.ax.tick_params(labelsize=TICK_FONT_SIZE, colors=TEXT_COLOR, width=MAJOR_TICK_WIDTH, length=MAJOR_TICK_LENGTH)
    cbar.outline.set_linewidth(AXIS_LINEWIDTH)
    cbar.outline.set_edgecolor(TEXT_COLOR)

    fig.suptitle(
        'EVHost-Unique TP Species Across Models',
        fontsize=TITLE_FONT_SIZE,
        fontweight='normal',
        color=TEXT_COLOR,
        y=0.985,
    )
    fig.subplots_adjust(left=0.03, right=0.93, top=0.88, bottom=0.18)
    save_figure_with_pdf(fig, output_path, dpi=PUBLICATION_DPI, facecolor='#ffffff')
    plt.close(fig)


# Normalize species names for UpSet intersection matching.
def normalize_upset_species_name(species):
    """Normalize species names for UpSet intersection matching."""
    text = str(species).strip()
    if not text or text == 'nan':
        return ''
    if text.lower().startswith('influenza a virus'):
        return 'Influenza A virus'
    return text


# Upset membership col step used by this workflow.
def upset_membership_col(model):
    label = model_display_label(model)
    safe_label = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in label)
    safe_label = '_'.join(part for part in safe_label.split('_') if part)
    return f'in_{safe_label}'


# Build exact TP-species intersections for an UpSet plot.
def build_tp_species_upset_summary(tp_species, models):
    """Build exact TP-species intersections for an UpSet plot."""
    model_sets = {}
    for model in models:
        model_sets[model] = {
            normalized
            for normalized in (
                normalize_upset_species_name(species)
                for species in tp_species.get(model, set())
            )
            if normalized
        }

    all_species = sorted(set().union(*model_sets.values())) if model_sets else []
    combo_to_species = {}
    for species in all_species:
        combo = tuple(model for model in models if species in model_sets[model])
        if combo:
            combo_to_species.setdefault(combo, []).append(species)

    rows = []
    for combo, species_list in combo_to_species.items():
        displays = [model_display_label(model) for model in combo]
        row = {
            'intersection_id': ' + '.join(displays),
            'models': '; '.join(combo),
            'model_display': '; '.join(displays),
            'n_models': len(combo),
            'n_species': len(species_list),
            'contains_EVHost': int('EVHost' in combo),
            'species': '; '.join(species_list),
        }
        for model in models:
            row[upset_membership_col(model)] = int(model in combo)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return summary_df, model_sets

    summary_df = summary_df.sort_values(
        ['n_species', 'contains_EVHost', 'n_models', 'intersection_id'],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    return summary_df, model_sets


# Upset combo color step used by this workflow.
def upset_combo_color(row):
    if row.get(upset_membership_col('EVHost'), 0) == 1:
        return EVHOST_COLOR
    return BASELINE_COLOR


# Format set-size bar labels with TP-species coverage only.
def format_upset_set_size_label(model, model_sets, total_tp_species):
    """Format set-size bar labels with TP-species coverage only."""
    n_tp_species = len(model_sets.get(model, set()))
    percentage = 100 * n_tp_species / total_tp_species if total_tp_species else 0
    return f'{percentage:.1f}%'


# Plot exact TP-species set intersections across models.
def plot_tp_species_upset(tp_species, models, output_path, max_intersections=30):
    """Plot exact TP-species set intersections across models."""
    summary_df, model_sets = build_tp_species_upset_summary(tp_species, models)
    if summary_df.empty:
        print('  No TP species available for UpSet plot.')
        return

    summary_csv = os.path.join(OUTPUT_DIR, 'unique_tp_species_upset_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f'Saved: {summary_csv}')

    plot_intersections = min(max_intersections, max(10, int(round(UPSET_PANEL_WIDTH_CM * 2.0))))
    plot_df = summary_df.head(plot_intersections).copy()
    if len(summary_df) > len(plot_df):
        print(f'  UpSet plot shows top {len(plot_df)} of {len(summary_df)} intersections.')

    n_intersections = len(plot_df)
    n_models = len(models)
    x = np.arange(n_intersections)
    y = np.arange(n_models)
    total_tp_species = len(set().union(*model_sets.values())) if model_sets else 0
    model_labels = [model_display_label(model) for model in models]
    set_sizes = np.array([len(model_sets.get(model, set())) for model in models], dtype=int)
    set_size_labels = [
        format_upset_set_size_label(model, model_sets, total_tp_species)
        for model in models
    ]

    fig_width_cm = UPSET_PANEL_WIDTH_CM
    fig_height_cm = 8.0
    fig = plt.figure(
        figsize=exact_figure_size_from_cm(fig_width_cm, fig_height_cm),
        facecolor='#ffffff',
    )
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[2.85, 2.15],
        width_ratios=[2.15, 5.05, 0.95],
        hspace=0.05,
        wspace=0.05,
    )
    ax_bar = fig.add_subplot(grid[0, 1])
    ax_labels = fig.add_subplot(grid[1, 0])
    ax_matrix = fig.add_subplot(grid[1, 1], sharex=ax_bar, sharey=ax_labels)
    ax_set = fig.add_subplot(grid[1, 2], sharey=ax_labels)

    bar_colors = [upset_combo_color(row) for _, row in plot_df.iterrows()]
    ax_bar.bar(x, plot_df['n_species'].values, color=bar_colors, width=0.62, edgecolor='none')
    max_intersection = max(plot_df['n_species'].max(), 1)
    label_offset = max(0.25, max_intersection * 0.025)
    for xi, value in zip(x, plot_df['n_species'].values):
        ax_bar.text(
            xi,
            value + label_offset,
            str(int(value)),
            ha='center',
            va='bottom',
            fontsize=ANNOTATION_FONT_SIZE,
            color=TEXT_COLOR,
        )
    ax_bar.set_ylabel('Intersection\nTP species', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax_bar.set_xlim(-0.85, n_intersections - 0.5)
    ax_bar.set_ylim(0, max_intersection + label_offset * 4)
    ax_bar.set_xticks([])
    ax_bar.set_axisbelow(True)
    ax_bar.grid(axis='y', color=LIGHT_GRID_COLOR, linewidth=0.5)
    ax_bar.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax_bar.tick_params(axis='y', labelsize=TICK_FONT_SIZE, colors=TEXT_COLOR)
    style_clean_axis(ax_bar, show_left=True, show_bottom=False)

    set_colors = [EVHOST_COLOR if model == 'EVHost' else BASELINE_COLOR for model in models]
    ax_set.barh(y, set_sizes, color=set_colors, height=0.62, edgecolor='none')
    max_set_size = max(set_sizes.max(), 1) if len(set_sizes) else 1
    set_label_offset = max(0.22, max_set_size * 0.012)
    for yi, value, label in zip(y, set_sizes, set_size_labels):
        ax_set.text(
            value + set_label_offset,
            yi,
            label,
            ha='left',
            va='center',
            fontsize=ANNOTATION_FONT_SIZE,
            color=TEXT_COLOR,
            clip_on=False,
        )
    ax_set.set_xlim(0, max_set_size * 1.16)
    ax_set.set_ylim(n_models - 0.5, -0.5)
    ax_set.set_yticks(y)
    ax_set.set_yticklabels([])
    ax_set.set_xlabel('Set size', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax_set.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax_set.grid(axis='x', color=LIGHT_GRID_COLOR, linewidth=0.5)
    ax_set.tick_params(axis='both', labelsize=TICK_FONT_SIZE, colors=TEXT_COLOR, length=0)
    style_clean_axis(ax_set, show_left=False, show_bottom=True)

    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(n_models - 0.5, -0.5)
    ax_labels.set_xticks([])
    ax_labels.set_yticks(y)
    apply_editable_yticklabels(ax_labels, model_labels, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR, x=0.995)
    ax_labels.tick_params(axis='both', length=0, colors=TEXT_COLOR)
    style_clean_axis(ax_labels, show_left=False, show_bottom=False)

    for yi in y:
        if yi % 2 == 0:
            ax_matrix.axhspan(yi - 0.5, yi + 0.5, color='#f7f8fa', zorder=0)

    for xi, (_, row) in zip(x, plot_df.iterrows()):
        active_y = [idx for idx, model in enumerate(models) if row[upset_membership_col(model)] == 1]
        ax_matrix.scatter(
            [xi] * n_models,
            y,
            s=12,
            color=GRID_COLOR,
            edgecolor='none',
            zorder=1,
        )
        combo_color = upset_combo_color(row)
        if len(active_y) > 1:
            ax_matrix.plot(
                [xi, xi],
                [min(active_y), max(active_y)],
                color=combo_color,
                linewidth=1.0,
                zorder=2,
            )
        ax_matrix.scatter(
            [xi] * len(active_y),
            active_y,
            s=16,
            color=combo_color,
            edgecolor='none',
            zorder=3,
        )

    ax_matrix.set_xlim(-0.85, n_intersections - 0.5)
    ax_matrix.set_ylim(n_models - 0.5, -0.5)
    ax_matrix.set_yticks(y)
    ax_matrix.set_yticklabels([])
    ax_matrix.set_xticks([])
    ax_matrix.set_xlabel('Exact TP species intersections', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax_matrix.tick_params(axis='both', length=0, colors=TEXT_COLOR)
    style_clean_axis(ax_matrix, show_left=False, show_bottom=False)

    fig.suptitle(
        'TP Species Intersections Across Models',
        fontsize=TITLE_FONT_SIZE,
        fontweight='normal',
        color=TEXT_COLOR,
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.15)
    save_figure_with_pdf(fig, output_path, dpi=PUBLICATION_DPI, facecolor='#ffffff')
    plt.close(fig)


# Run the script workflow from data loading through output generation.
def main():
    print('=' * 65)
    print('Unique TP Discovery Analysis')
    print('=' * 65)

    tp_species = compute_tp_species()
    models = [m for m in MODEL_ORDER if m in tp_species]

    # Count total label=1 species across all data sources (only overlapping samples)
    # From Excel (overlapping with our predictions)
    excel_df_main = pd.read_excel(EXCEL_PATH, sheet_name=0)
    excel_df_main['label'] = pd.to_numeric(excel_df_main.get('label'), errors='coerce')
    sp_col_main = next((c for c in ['Species', 'species'] if c in excel_df_main.columns), None)
    if sp_col_main:
        excel_df_main[sp_col_main] = excel_df_main[sp_col_main].map(normalize_species_name)
    all_positive_species = set()
    if sp_col_main:
        # Filter to future samples using our IDs
        our_pred_dfs = []
        for p in [OUR_RESULTS_PATH, OUR_SARS_PATH, OUR_FLU_PATH]:
            if os.path.exists(p):
                our_pred_dfs.append(pd.read_csv(p))
        if our_pred_dfs:
            our_all = pd.concat(our_pred_dfs, ignore_index=True)
            our_all['ID'] = our_all['ID'].astype(str).str.strip()
            our_id_set = set(our_all['ID'].tolist()) | set(our_all['ID'].str.split('.').str[0].tolist())
            refseq_col_m = 'refseq.id' if 'refseq.id' in excel_df_main.columns else None
            if refseq_col_m:
                excel_df_main['_rid'] = excel_df_main[refseq_col_m].astype(str).str.strip()
                excel_df_main['_rbid'] = excel_df_main['_rid'].str.split('.').str[0]
                fut_m = excel_df_main['_rid'].isin(our_id_set) | excel_df_main['_rbid'].isin(our_id_set)
            else:
                fut_m = pd.Series(True, index=excel_df_main.index)
            all_positive_species |= set(
                excel_df_main.loc[(excel_df_main['label'] == 1) & fut_m, sp_col_main]
                .astype(str).str.strip().unique()
            )
    # From SARS/Influenza metadata (host_label or label column)
    for mpath in [SARS_META_PATH, FLU_META_PATH]:
        if not os.path.exists(mpath):
            continue
        mdf = pd.read_csv(mpath, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
        lbl_col = next((c for c in ['host_label', 'label'] if c in mdf.columns), None)
        msp_col = next((c for c in ['Species', 'Organism_Name', 'name'] if c in mdf.columns), None)
        if lbl_col and msp_col:
            mdf[lbl_col] = pd.to_numeric(mdf[lbl_col], errors='coerce')
            mdf[msp_col] = mdf[msp_col].map(normalize_species_name)
            all_positive_species |= set(mdf.loc[mdf[lbl_col] == 1, msp_col].astype(str).str.strip().unique())
    # Remove nan
    all_positive_species = {s for s in all_positive_species if isinstance(s, str) and s != 'nan'}
    total_positive_species = len(all_positive_species)

    # Compute unique TP species per model
    unique_tp = {}
    for model in models:
        others = set()
        for other in models:
            if other != model:
                others |= tp_species[other]
        unique = tp_species[model] - others
        unique_tp[model] = unique

    # Debug: check SARS-CoV-2 related species
    print('\n  Debug: SARS-CoV-2 related species per model:')
    for model in models:
        sars_sp = [s for s in tp_species[model] if 'sars' in s.lower() or 'cov-2' in s.lower() or 'cov2' in s.lower() or 'wuhan' in s.lower()]
        if sars_sp:
            print(f'    {model}: {sars_sp[:5]}{"..." if len(sars_sp) > 5 else ""}')

    # Summary table
    rows = []
    for m in models:
        rows.append({
            'model': m,
            'total_tp_species': len(tp_species[m]),
            'total_tp_samples': tp_species.get(f'_samples_{m}', 0),
            'unique_tp_species': len(unique_tp[m]),
        })
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(OUTPUT_DIR, 'unique_tp_discovery_summary.csv')
    summary.to_csv(summary_path, index=False)
    print(f'\nSaved: {summary_path}')

    # Print
    print(f'\n{"Model":<20s} {"Total TP species":>18s} {"Unique TP species":>18s}')
    print('-' * 58)
    for _, r in summary.iterrows():
        print(f'{r["model"]:<20s} {r["total_tp_species"]:>18d} {r["unique_tp_species"]:>18d}')

    # Export unique species lists
    for m in models:
        if not unique_tp[m]:
            continue
        udf = pd.DataFrame({'species': sorted([s for s in unique_tp[m] if isinstance(s, str) and s != 'nan'])})
        upath = os.path.join(OUTPUT_DIR, f'unique_tp_species_{m}.csv')
        udf.to_csv(upath, index=False)
        print(f'\n  {m}: {len(unique_tp[m])} unique TP species -> {upath}')
        for sp in udf['species'].tolist()[:10]:
            print(f'    - {sp}')
        if len(unique_tp[m]) > 10:
            print(f'    ... and {len(unique_tp[m]) - 10} more')

    evhost_unique_summary = build_evhost_unique_tp_detection_summary(
        unique_tp.get('EVHost', set()),
        models,
    )
    if not evhost_unique_summary.empty:
        heatmap_summary_path = os.path.join(OUTPUT_DIR, 'evhost_unique_tp_species_heatmap_summary.csv')
        evhost_unique_summary.to_csv(heatmap_summary_path, index=False)
        print(f'\nSaved: {heatmap_summary_path}')

        heatmap_path = os.path.join(OUTPUT_DIR, 'evhost_unique_tp_species_heatmap.png')
        plot_evhost_unique_tp_heatmap(evhost_unique_summary, models, heatmap_path)

    upset_path = os.path.join(OUTPUT_DIR, 'unique_tp_species_upset.png')
    plot_tp_species_upset(tp_species, models, upset_path)

    print('\n' + '=' * 65)
    print('Done.')
    print('=' * 65)


if __name__ == '__main__':
    main()

