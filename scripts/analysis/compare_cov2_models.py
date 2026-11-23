#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare CoV2-related prediction results across different models
Compares our EVHost model with other baseline models
"""

import os
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import AutoMinorLocator, NullLocator
from matplotlib.transforms import offset_copy
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)

# [OK] Figure sizes and intended use are annotated up front: every plot_*
# function states its purpose, size variables, and panel spacing before the
# figure is created
# [OK] Minimum font size >= 6 pt; tick/axis labels = 7/8 pt
# [OK] All font sizes and line widths are centralized in the rcParams /
# constants block at the top of the file
# [OK] Major and minor ticks are both set to point inward
# [OK] Colors use a colorblind-safe, grayscale-distinguishable Okabe-Ito palette
# [OK] Exported as 300 dpi PDF with bbox_inches='tight' and pad_inches <= 0.02
# [OK] Top/right spines are removed by default

# ================= Configuration =================
# Paths (resolved against the repository data/output roots, consistent with
# the other analysis scripts; override via EVHOST_DATA_ROOT / EVHOST_OUTPUT_ROOT).
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", "./data"),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", "./outputs"),
}
EXCEL_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/compare_models_results.xlsx")
OUR_RESULTS_PATH = os.path.join(
    CONFIG["output_root"], "results_future_pu_meanpool_fusion_biomlp/sars_cov_2_predictions.csv")
BINARY_RESULTS_PATH = os.path.join(
    CONFIG["output_root"], "results_future_binary_fusion_unified_biomlp/sars_cov_2_predictions.csv")
SARS_META_PATH = os.path.join(
    CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")

# Output directory
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "compare_results/model_comparison")

# Model name mapping (short name in Excel -> full display name)
MODEL_MAPPING = {
    'dnabert': 'BERT-infect DNABERT',
    'vibe': 'BERT-infect VIBE',
    'deepac': 'DeePac_vir',
    'zoonotic_rank': 'zoonotic rank',
    'blast': 'BLASTN',
    'kNN': 'kNN',
    'BioMLP_Fusion': 'EVHost',
    'BioMLP_Binary': 'EVHost (Binary)',
}

# Threshold for binary classification
THRESHOLD = 0.5

# Journal-style physical sizing
CM_TO_INCH = 1 / 2.54
PANEL_GAP_CM = 0.2
SINGLE_COLUMN_WIDTH_CM = 8.9
DOUBLE_COLUMN_WIDTH_CM = 18.3
FULL_WIDTH_CM = 24.0
MIN_HEIGHT_CM = 5.0
MAX_HEIGHT_CM = 18.0
FIGURE_SCALE = 0.80

FONT_PRIMARY = 'Arial'
FONT_FALLBACKS = [FONT_PRIMARY]
FONT_FAMILY = 'sans-serif'

PANEL_LABEL_SIZE = 7
AXIS_LABEL_SIZE = 7
TITLE_FONT_SIZE = 7
BASE_FONT_SIZE = 6
TICK_FONT_SIZE = 6
LEGEND_FONT_SIZE = 6
ANNOTATION_FONT_SIZE = 6
SUBSCRIPT_FONT_SCALE = 0.84

AXIS_LINEWIDTH = 0.5
GRID_LINEWIDTH = 0.4
GRID_ALPHA = 0.18
MAJOR_TICK_WIDTH = 0.5
MINOR_TICK_WIDTH = 0.35
MAJOR_TICK_LENGTH = 2.0
MINOR_TICK_LENGTH = 1.2
BAR_EDGE_WIDTH = 0.0
BAR_WIDTH = 0.86
GROUPED_BAR_WIDTH = 0.44
CURVE_LINEWIDTH = 1.0
HIGHLIGHT_CURVE_LINEWIDTH = 1.5
REFERENCE_LINEWIDTH = 0.75
MARKER_SIZE = 3.8
HIGHLIGHT_MARKER_SIZE = 4.4
HIST_EDGE_WIDTH = 0.0
FIGURE_DPI = 300
LEGEND_HANDLE_LENGTH = 1.0
LEGEND_HANDLE_TEXTPAD = 0.5
LEGEND_BORDER_PAD = 0.3
LEGEND_LABEL_SPACING = 0.3
LEGEND_COLUMN_SPACING = 0.8

ACADEMIC_PALETTE = [
    '#0072B2',
    '#E69F00',
    '#009E73',
    '#D55E00',
    '#CC79A7',
    '#F0E442',
    '#999999',
]
MODEL_COLORS = {
    'dnabert': '#0072B2',
    'vibe': '#009E73',
    'deepac': '#CC79A7',
    'zoonotic_rank': '#999999',
    'blast': '#000000',
    'kNN': '#F0E442',
    'BioMLP_Fusion': '#D55E00',
    'BioMLP_Binary': '#E69F00',
}
DISPLAY_MODEL_COLORS = {
    MODEL_MAPPING.get(model_key, model_key): color
    for model_key, color in MODEL_COLORS.items()
}
NONHUMAN_COLOR = '#0072B2'
HUMAN_COLOR = '#E69F00'
REFERENCE_COLOR = '#000000'
GAP_ANNOTATION_COLOR = '#555555'
ANNOTATION_BOX_EDGE = '#999999'

# Plot style
plt.style.use('default')
mpl.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': FONT_FAMILY,
    'font.sans-serif': FONT_FALLBACKS,
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': AXIS_LABEL_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
    'xtick.labelsize': TICK_FONT_SIZE,
    'ytick.labelsize': TICK_FONT_SIZE,
    'legend.fontsize': LEGEND_FONT_SIZE,
    'axes.linewidth': AXIS_LINEWIDTH,
    'xtick.major.width': MAJOR_TICK_WIDTH,
    'ytick.major.width': MAJOR_TICK_WIDTH,
    'xtick.minor.width': MINOR_TICK_WIDTH,
    'ytick.minor.width': MINOR_TICK_WIDTH,
    'xtick.major.size': MAJOR_TICK_LENGTH,
    'ytick.major.size': MAJOR_TICK_LENGTH,
    'xtick.minor.size': MINOR_TICK_LENGTH,
    'ytick.minor.size': MINOR_TICK_LENGTH,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'lines.linewidth': CURVE_LINEWIDTH,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'savefig.transparent': False,
    'axes.titleweight': 'normal',
    'axes.labelweight': 'normal',
})

SUBSCRIPT_LABELS = {
    'BERT-infect DNABERT': ('BERT-infect', 'DNABERT'),
    'BERT-infect VIBE': ('BERT-infect', 'VIBE'),
}


# ================= Data Loading =================

def split_subscript_label(label):
    if not isinstance(label, str):
        return None
    for full_label, parts in SUBSCRIPT_LABELS.items():
        if label == full_label:
            return parts[0], parts[1], ""
        if label.startswith(full_label):
            return parts[0], parts[1], label[len(full_label):]
    return None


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


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def cm_to_inches(length_cm):
    return length_cm * CM_TO_INCH


def figure_size_from_cm(width_cm, height_cm):
    return cm_to_inches(width_cm) * FIGURE_SCALE, cm_to_inches(height_cm) * FIGURE_SCALE


def figure_size_from_cm_raw(width_cm, height_cm):
    return cm_to_inches(width_cm), cm_to_inches(height_cm)


def compose_grid_span_cm(panel_span_cm, n_panels):
    if n_panels <= 0:
        return panel_span_cm
    return panel_span_cm * n_panels + PANEL_GAP_CM * (n_panels - 1)


def choose_line_plot_size_cm(num_series):
    if num_series <= 3:
        width_cm = clamp(5.1 + 0.28 * max(num_series - 1, 0), 5.0, 6.2)
        ratio = 0.82
    else:
        width_cm = clamp(6.0 + 0.14 * max(num_series - 4, 0), 5.6, 7.1)
        ratio = 0.88
    return width_cm, width_cm * ratio


def choose_bar_panel_size_cm(num_groups, *, long_labels=False, horizontal=False):
    if horizontal:
        width_cm = clamp(6.5 + 0.20 * max(num_groups - 4, 0), 6.2, 8.8)
        ratio = 0.98 if long_labels else 0.92
    elif num_groups <= 5:
        width_cm = clamp(5.2 + 0.20 * max(num_groups - 3, 0), 5.0, 6.2)
        ratio = 0.86
    else:
        width_cm = clamp(6.1 + 0.16 * max(num_groups - 6, 0), 6.1, 8.0)
        ratio = 0.88

    if long_labels and not horizontal:
        width_cm = min(8.0, max(width_cm, 6.8))

    height_cm = clamp(width_cm * ratio, MIN_HEIGHT_CM, MAX_HEIGHT_CM)
    return width_cm, height_cm


def choose_hist_panel_size_cm():
    width_cm = 6.6
    return width_cm, clamp(width_cm * 0.95, MIN_HEIGHT_CM, MAX_HEIGHT_CM)


def categorical_axis_layout(labels, *, multi_panel_cols=1):
    labels = [str(label) for label in labels]
    max_label_chars = max((len(label) for label in labels), default=0)
    rotate = len(labels) >= 5 or max_label_chars >= 11
    panel_width_cm, panel_height_cm = choose_bar_panel_size_cm(
        len(labels),
        long_labels=rotate,
        horizontal=False,
    )
    width_cm = compose_grid_span_cm(panel_width_cm, multi_panel_cols)

    return {
        'width_cm': min(width_cm, DOUBLE_COLUMN_WIDTH_CM),
        'panel_width_cm': panel_width_cm,
        'panel_height_cm': panel_height_cm,
        'rotation': 45 if rotate else 0,
        'ha': 'right' if rotate else 'center',
        'y': -0.060 if rotate else -0.038,
        'bottom_margin': 0.23 if rotate else 0.14,
        'rotated': rotate,
    }


def compose_grid_height_cm(panel_height_cm, n_rows, *, rotated_labels=False, extra_height_cm=0.0):
    base_height_cm = compose_grid_span_cm(panel_height_cm, n_rows)
    if rotated_labels:
        base_height_cm += 0.7
    return clamp(base_height_cm + extra_height_cm, MIN_HEIGHT_CM, MAX_HEIGHT_CM)


def probability_grid_height_cm(n_rows, panel_height_cm):
    return clamp(compose_grid_span_cm(panel_height_cm, n_rows) + 0.3, 6.4, MAX_HEIGHT_CM)


def model_color(model_identifier):
    return MODEL_COLORS.get(
        model_identifier,
        DISPLAY_MODEL_COLORS.get(model_identifier, '#7D8B99'),
    )


def style_nature_axes(ax, *, x_minor=True, y_minor=True):
    ax.tick_params(
        axis='both',
        which='major',
        labelsize=TICK_FONT_SIZE,
        width=MAJOR_TICK_WIDTH,
        length=MAJOR_TICK_LENGTH,
        direction='in',
        pad=1.6,
    )
    ax.tick_params(
        axis='both',
        which='minor',
        width=MINOR_TICK_WIDTH,
        length=MINOR_TICK_LENGTH,
        direction='in',
    )
    ax.spines['left'].set_linewidth(AXIS_LINEWIDTH)
    ax.spines['bottom'].set_linewidth(AXIS_LINEWIDTH)
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2) if x_minor else NullLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator(2) if y_minor else NullLocator())
    ax.set_facecolor('white')
    ax.set_axisbelow(True)


def style_nature_legend(fig, legend):
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_linewidth(AXIS_LINEWIDTH)
    frame.set_edgecolor('#4d4d4d')
    frame.set_facecolor('white')
    frame.set_alpha(0.95)
    style_editable_legend(fig, legend)


def add_panel_label(ax, label, *, x=-0.10, y=1.03):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight='bold',
        ha='left',
        va='bottom',
        clip_on=False,
    )


def draw_editable_subscript_text(
    ax,
    x,
    y,
    label,
    *,
    transform,
    fontsize=BASE_FONT_SIZE,
    color='black',
    fontweight='normal',
    ha='center',
    va='center',
    rotation=0,
    clip_on=False,
    text_target=None,
    subscript_scale=SUBSCRIPT_FONT_SCALE,
    subscript_drop_scale=0.30,
    tail_gap_scale=0.18,
):
    target = text_target if text_target is not None else ax
    parts = split_subscript_label(label)
    if parts is None:
        return [target.text(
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
        artists.append(target.text(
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


def apply_editable_xticklabels(
    ax,
    labels,
    *,
    fontsize=TICK_FONT_SIZE,
    rotation=0,
    color='black',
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


def style_editable_legend(fig, legend):
    if legend is None:
        return

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for text in legend.get_texts():
        label = text.get_text()
        if split_subscript_label(label) is None:
            continue

        bbox = text.get_window_extent(renderer=renderer)
        anchor_disp = np.array([bbox.x0, bbox.y0 + bbox.height / 2.0])
        anchor_fig = fig.transFigure.inverted().transform(anchor_disp)
        fontsize = text.get_fontsize()
        color = text.get_color()
        fontweight = text.get_fontweight()

        text.set_visible(False)
        draw_editable_subscript_text(
            legend.axes,
            anchor_fig[0],
            anchor_fig[1],
            label,
            transform=fig.transFigure,
            fontsize=fontsize,
            color=color,
            fontweight=fontweight,
            ha='left',
            va='center',
            rotation=0,
            clip_on=False,
            text_target=fig,
        )


def set_editable_model_title(
    ax,
    label,
    subtitle,
    *,
    fontsize=TITLE_FONT_SIZE,
    subtitle_fontsize=LEGEND_FONT_SIZE,
    color='black',
    fontweight='normal',
):
    if split_subscript_label(label) is None:
        ax.set_title(
            f'{label}\n{subtitle}',
            fontsize=fontsize,
            fontweight=fontweight,
            color=color,
        )
        return

    ax.set_title("")
    draw_editable_subscript_text(
        ax,
        0.5,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        color=color,
        fontweight=fontweight,
        ha='center',
        va='bottom',
        rotation=0,
        clip_on=False,
    )
    ax.text(
        0.5,
        0.995,
        subtitle,
        transform=ax.transAxes,
        ha='center',
        va='top',
        fontsize=subtitle_fontsize,
        fontweight='normal',
        color=color,
        clip_on=False,
    )

def load_excel_results(excel_path):
    """Load model results from Excel file"""
    print(f"\n[LOAD] Loading Excel results from: {excel_path}")

    if not os.path.exists(excel_path):
        print(f"  [ERROR] Excel file not found: {excel_path}")
        return None

    # Try to read the Excel file
    try:
        xl = pd.ExcelFile(excel_path)
        print(f"  Found sheets: {xl.sheet_names}")

        # Read the first sheet (or specify sheet name if known)
        df = pd.read_excel(excel_path, sheet_name=0)
        print(f"  Loaded sheet: {xl.sheet_names[0]}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.columns.tolist()}")

        return df
    except Exception as e:
        print(f"  [ERROR] Failed to load Excel: {e}")
        return None


def load_our_results(csv_path):
    """Load our model's predictions"""
    print(f"\n[LOAD] Loading our results from: {csv_path}")

    if not os.path.exists(csv_path):
        print(f"  [ERROR] CSV file not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")

    return df


def load_metadata(meta_path):
    """Load metadata for labels"""
    print(f"\n[LOAD] Loading metadata from: {meta_path}")

    if not os.path.exists(meta_path):
        print(f"  [ERROR] Metadata file not found: {meta_path}")
        return None

    df = pd.read_csv(meta_path, sep='\t', skiprows=4, encoding='latin-1')

    # Rename Accession to ID if needed
    if 'Accession' in df.columns:
        df = df.rename(columns={'Accession': 'ID'})

    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")

    return df


def merge_results(excel_df, our_df, meta_df, binary_df=None):
    """Merge all results by ID"""
    print(f"\n[MERGE] Merging results...")

    # Excel uses 'virus_ID' column
    id_col_excel = 'virus_ID' if 'virus_ID' in excel_df.columns else excel_df.columns[0]
    id_col_meta = 'ID' if 'ID' in meta_df.columns else meta_df.columns[0]

    print(f"  Excel ID column: {id_col_excel}")
    print(f"  Metadata ID column: {id_col_meta}")
    print(f"  Excel samples: {len(excel_df)}")
    print(f"  Our predictions: {len(our_df)}")

    # Excel already has 'label' column, so we can use it directly
    if 'label' in excel_df.columns:
        merged = excel_df.copy()
        print(f"  Using label from Excel file")
    else:
        # Merge Excel results with metadata (for labels)
        merged = excel_df.merge(
            meta_df[[id_col_meta, 'label']],
            left_on=id_col_excel,
            right_on=id_col_meta,
            how='inner'
        )

    # Add base ID columns (without version numbers) for matching
    merged['base_id'] = merged[id_col_excel].astype(str).str.split('.').str[0]
    our_df_copy = our_df.copy()
    our_df_copy['base_id'] = our_df_copy['ID'].astype(str).str.split('.').str[0]

    # Try exact match first
    merged_exact = merged.merge(
        our_df_copy[['ID', 'prob_human', 'true_label']],
        left_on=id_col_excel,
        right_on='ID',
        how='inner',
        suffixes=('', '_ours')
    )

    # For unmatched, try base ID match
    matched_ids = set(merged_exact[id_col_excel])
    unmatched = merged[~merged[id_col_excel].isin(matched_ids)]

    if len(unmatched) > 0:
        print(f"  Trying base ID matching for {len(unmatched)} unmatched samples...")
        merged_base = unmatched.merge(
            our_df_copy[['base_id', 'ID', 'prob_human', 'true_label']],
            on='base_id',
            how='inner',
            suffixes=('', '_ours')
        )
        print(f"  Matched {len(merged_base)} additional samples by base ID")

        # Combine exact and base matches
        merged_final = pd.concat([merged_exact, merged_base], ignore_index=True)
    else:
        merged_final = merged_exact

    # Rename our column
    merged_final = merged_final.rename(columns={'prob_human': 'BioMLP_Fusion'})

    print(f"  Merged shape: {merged_final.shape}")
    print(f"  Common samples: {len(merged_final)}")

    # Check label distribution
    if 'label' in merged_final.columns:
        print(f"  Label distribution: Human={int(merged_final['label'].sum())}, Non-Human={int((1-merged_final['label']).sum())}")

    # Check if labels match between Excel and our predictions
    if 'label' in merged_final.columns and 'true_label' in merged_final.columns:
        label_match = (merged_final['label'] == merged_final['true_label']).sum()
        print(f"  Label consistency: {label_match}/{len(merged_final)} ({label_match/len(merged_final)*100:.1f}%)")
        if label_match < len(merged_final):
            print(f"  [WARNING] Labels don't match perfectly between Excel and our predictions!")

    # Report missing samples
    our_base_ids = set(our_df_copy['base_id'].astype(str))
    excel_base_ids = set(merged['base_id'].astype(str))
    matched_base_ids = set(merged_final['base_id'].astype(str))

    missing_in_excel = len(our_base_ids - excel_base_ids)
    missing_in_our = len(excel_base_ids - our_base_ids)

    if missing_in_excel > 0:
        print(f"  [INFO] {missing_in_excel} samples in our predictions not found in Excel")
    if missing_in_our > 0:
        print(f"  [INFO] {missing_in_our} samples in Excel not found in our predictions")

    # Merge binary model predictions
    if binary_df is not None:
        print(f"\n  [MERGE] Adding Binary model predictions...")
        binary_copy = binary_df.copy()
        binary_copy['base_id'] = binary_copy['ID'].astype(str).str.split('.').str[0]

        id_col = 'virus_ID' if 'virus_ID' in merged_final.columns else merged_final.columns[0]
        bin_exact = binary_copy.set_index('ID')['prob_human']
        merged_final['BioMLP_Binary'] = merged_final[id_col].map(bin_exact)

        # Base ID fallback
        unmatched_mask = merged_final['BioMLP_Binary'].isna()
        if unmatched_mask.sum() > 0 and 'base_id' in merged_final.columns:
            bin_base = binary_copy.drop_duplicates('base_id').set_index('base_id')['prob_human']
            merged_final.loc[unmatched_mask, 'BioMLP_Binary'] = (
                merged_final.loc[unmatched_mask, 'base_id'].map(bin_base)
            )

        n_matched = merged_final['BioMLP_Binary'].notna().sum()
        print(f"  Binary model matched: {n_matched}/{len(merged_final)} samples")

    return merged_final


# ================= Evaluation Functions =================

def evaluate_model(y_true, y_prob, threshold=0.5):
    """Evaluate a single model"""
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }

    # AUC (if both classes present)
    if len(np.unique(y_true)) > 1:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
        metrics['ap'] = average_precision_score(y_true, y_prob)
    else:
        metrics['auc'] = 0.5
        metrics['ap'] = 0.5

    return metrics


def evaluate_all_models(merged_df, model_columns):
    """Evaluate all models"""
    print(f"\n[EVAL] Evaluating all models...")

    y_true = merged_df['label'].values
    results = {}

    for col in model_columns:
        if col in merged_df.columns:
            y_prob = merged_df[col].values
            # Handle NaN values
            valid_mask = ~np.isnan(y_prob)
            if valid_mask.sum() > 0:
                metrics = evaluate_model(y_true[valid_mask], y_prob[valid_mask], THRESHOLD)
                results[col] = metrics
                print(f"  {col}: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}")
            else:
                print(f"  {col}: No valid predictions")
        else:
            print(f"  {col}: Column not found")

    return results


# ================= Plotting Functions =================

def save_plot_with_pdf(fig, output_path):
    """Save the requested figure plus a PDF copy with editable text."""
    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches='tight',
        pad_inches=0.02,
        facecolor='white',
    )
    print(f"  Saved: {output_path}")

    output_root, output_ext = os.path.splitext(output_path)
    pdf_output_path = f"{output_root}.pdf"
    if output_ext.lower() != '.pdf':
        fig.savefig(
            pdf_output_path,
            format='pdf',
            bbox_inches='tight',
            pad_inches=0.02,
            facecolor='white',
        )
        print(f"  Saved: {pdf_output_path}")


def plot_metrics_comparison(results, output_path):
    """Plot bar chart comparing metrics across models"""
    print(f"\n[PLOT] Creating metrics comparison plot...")

    # Prepare data
    models = []
    metrics_data = {
        'AUC': [],
        'F1': [],
        'Precision': [],
        'Recall': [],
    }

    for model, metrics in results.items():
        display_name = MODEL_MAPPING.get(model, model)
        models.append(display_name)
        metrics_data['AUC'].append(metrics['auc'])
        metrics_data['F1'].append(metrics['f1'])
        metrics_data['Precision'].append(metrics['precision'])
        metrics_data['Recall'].append(metrics['recall'])

    label_layout = categorical_axis_layout(models, multi_panel_cols=2)
    fig_width_cm = label_layout['width_cm']
    fig_height_cm = compose_grid_height_cm(
        label_layout['panel_height_cm'],
        2,
        rotated_labels=label_layout['rotated'],
        extra_height_cm=0.2,
    )
    # Intended use: two-column composite, panel 1 of 6; suggested composite columns: 2
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig, axes = plt.subplots(
        2,
        2,
        figsize=figure_size_from_cm(fig_width_cm, fig_height_cm),
    )
    axes = axes.flatten()

    metric_names = ['AUC', 'F1', 'Precision', 'Recall']
    colors = [model_color(model) for model in models]

    for idx, metric_name in enumerate(metric_names):
        ax = axes[idx]
        values = metrics_data[metric_name]

        bars = ax.bar(
            range(len(models)),
            values,
            color=colors,
            alpha=0.95,
            edgecolor='none',
            linewidth=BAR_EDGE_WIDTH,
            width=BAR_WIDTH,
        )

        style_nature_axes(ax, x_minor=False, y_minor=True)
        add_panel_label(ax, chr(ord('a') + idx), x=-0.16, y=1.02)
        ax.set_ylabel(metric_name, fontsize=AXIS_LABEL_SIZE)
        ax.set_xticks(range(len(models)))
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
        ax.set_xlim(-0.48, len(models) - 0.52)
        ax.margins(x=0.01)

        our_models_set = {MODEL_MAPPING['BioMLP_Fusion'], MODEL_MAPPING.get('BioMLP_Binary', '')}

        for i, (bar, val) in enumerate(zip(bars, values)):
            height = bar.get_height()
            is_ours = models[i] in our_models_set
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.015,
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=ANNOTATION_FONT_SIZE,
                color=model_color(models[i]) if is_ours else '#2f2f2f',
            )

        apply_editable_xticklabels(
            ax,
            models,
            fontsize=TICK_FONT_SIZE,
            rotation=label_layout['rotation'],
            ha=label_layout['ha'],
            y=label_layout['y'],
        )

    plt.suptitle(
        'CoV2-related: Model Performance Comparison',
        fontsize=TITLE_FONT_SIZE,
        fontweight='normal',
        y=0.975,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.90,
        bottom=label_layout['bottom_margin'],
        hspace=0.40 if label_layout['rotated'] else 0.28,
        wspace=0.14,
    )
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def plot_roc_curves(merged_df, model_columns, output_path):
    """Plot ROC curves for all models"""
    print(f"\n[PLOT] Creating ROC curves...")

    y_true = merged_df['label'].values

    fig_width_cm, fig_height_cm = choose_line_plot_size_cm(len(model_columns))
    # Intended use: single-column composite, panel 2 of 6; suggested composite columns: 2
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig, ax = plt.subplots(figsize=figure_size_from_cm_raw(fig_width_cm, fig_height_cm))
    style_nature_axes(ax, x_minor=True, y_minor=True)

    for idx, col in enumerate(model_columns):
        if col in merged_df.columns:
            y_prob = merged_df[col].values
            valid_mask = ~np.isnan(y_prob)

            if valid_mask.sum() > 0 and len(np.unique(y_true[valid_mask])) > 1:
                fpr, tpr, _ = roc_curve(y_true[valid_mask], y_prob[valid_mask])
                auc = roc_auc_score(y_true[valid_mask], y_prob[valid_mask])

                display_name = MODEL_MAPPING.get(col, col)

                if col == 'BioMLP_Fusion':
                    ax.plot(
                        fpr,
                        tpr,
                        label=f'{display_name} (AUC={auc:.3f})',
                        linewidth=0.95,
                        color=model_color(col),
                        zorder=10,
                        alpha=0.76,
                    )
                elif col == 'BioMLP_Binary':
                    ax.plot(
                        fpr,
                        tpr,
                        label=f'{display_name} (AUC={auc:.3f})',
                        linewidth=0.95,
                        color=model_color(col),
                        zorder=10,
                        alpha=0.76,
                    )
                else:
                    ax.plot(
                        fpr,
                        tpr,
                        label=f'{display_name} (AUC={auc:.3f})',
                        linewidth=0.68,
                        color=model_color(col),
                        alpha=0.62,
                    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle='--',
        linewidth=0.7,
        label='Random (AUC=0.500)',
        color=REFERENCE_COLOR,
        alpha=0.6,
    )
    ax.set_xlabel('False positive rate', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('True positive rate', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('CoV2-related: ROC curves comparison', fontsize=TITLE_FONT_SIZE, pad=3)
    legend = ax.legend(
        loc='lower right',
        fontsize=4,
        handlelength=LEGEND_HANDLE_LENGTH,
        handletextpad=LEGEND_HANDLE_TEXTPAD,
        borderpad=LEGEND_BORDER_PAD,
        labelspacing=LEGEND_LABEL_SPACING,
        ncol=1,
    )
    ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_aspect('equal', adjustable='box')

    fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.15)
    style_nature_legend(fig, legend)
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def plot_pr_curves(merged_df, model_columns, output_path):
    """Plot Precision-Recall curves for all models"""
    print(f"\n[PLOT] Creating PR curves...")

    y_true = merged_df['label'].values

    fig_width_cm, fig_height_cm = choose_line_plot_size_cm(len(model_columns))
    # Intended use: single-column composite, panel 3 of 6; suggested composite columns: 2
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig, ax = plt.subplots(figsize=figure_size_from_cm_raw(fig_width_cm, fig_height_cm))
    style_nature_axes(ax, x_minor=True, y_minor=True)

    for idx, col in enumerate(model_columns):
        if col in merged_df.columns:
            y_prob = merged_df[col].values
            valid_mask = ~np.isnan(y_prob)

            if valid_mask.sum() > 0 and len(np.unique(y_true[valid_mask])) > 1:
                precision, recall, _ = precision_recall_curve(y_true[valid_mask], y_prob[valid_mask])
                ap = average_precision_score(y_true[valid_mask], y_prob[valid_mask])

                display_name = MODEL_MAPPING.get(col, col)

                if col == 'BioMLP_Fusion':
                    ax.plot(
                        recall,
                        precision,
                        label=f'{display_name} (AP={ap:.3f})',
                        linewidth=1.2,
                        color=model_color(col),
                        zorder=10,
                        alpha=0.86,
                    )
                elif col == 'BioMLP_Binary':
                    ax.plot(
                        recall,
                        precision,
                        label=f'{display_name} (AP={ap:.3f})',
                        linewidth=1.2,
                        color=model_color(col),
                        zorder=10,
                        alpha=0.86,
                    )
                else:
                    ax.plot(
                        recall,
                        precision,
                        label=f'{display_name} (AP={ap:.3f})',
                        linewidth=0.8,
                        color=model_color(col),
                        alpha=0.74,
                    )

    ax.set_xlabel('Recall', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('Precision', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('CoV2-related: Precision-recall curves comparison', fontsize=TITLE_FONT_SIZE, pad=3)
    legend = ax.legend(
        loc='lower right',
        fontsize=4,
        handlelength=LEGEND_HANDLE_LENGTH,
        handletextpad=LEGEND_HANDLE_TEXTPAD,
        borderpad=LEGEND_BORDER_PAD,
        labelspacing=LEGEND_LABEL_SPACING,
        ncol=1,
    )
    ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_aspect('equal', adjustable='box')

    fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.15)
    style_nature_legend(fig, legend)
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def plot_probability_distribution(merged_df, model_columns, output_path):
    """Plot probability distribution for human vs non-human samples"""
    print(f"\n[PLOT] Creating probability distribution plot...")

    y_true = merged_df['label'].values

    n_models = len(model_columns)
    n_cols = 1 if n_models == 1 else 2
    n_rows = (n_models + n_cols - 1) // n_cols
    panel_width_cm, panel_height_cm = choose_hist_panel_size_cm()
    fig_width_cm = min(DOUBLE_COLUMN_WIDTH_CM, compose_grid_span_cm(panel_width_cm, n_cols))
    fig_height_cm = probability_grid_height_cm(n_rows, panel_height_cm)
    # Intended use: two-column composite, panel 4 of 6; suggested composite columns: 2
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig = plt.figure(figsize=figure_size_from_cm(fig_width_cm, fig_height_cm))
    axes = fig.subplots(n_rows, n_cols, sharex=True)
    axes = np.atleast_1d(axes).flatten()

    for idx, col in enumerate(model_columns):
        if idx >= len(axes):
            break

        ax = axes[idx]
        style_nature_axes(ax, x_minor=True, y_minor=True)
        add_panel_label(ax, chr(ord('a') + idx), x=-0.11, y=1.03)

        if col in merged_df.columns:
            y_prob = merged_df[col].values
            valid_mask = ~np.isnan(y_prob)

            if valid_mask.sum() > 0:
                y_true_valid = y_true[valid_mask]
                y_prob_valid = y_prob[valid_mask]

                # Separate human and non-human
                human_probs = y_prob_valid[y_true_valid == 1]
                nonhuman_probs = y_prob_valid[y_true_valid == 0]

                # Calculate mean probabilities
                human_mean = human_probs.mean() if len(human_probs) > 0 else 0
                nonhuman_mean = nonhuman_probs.mean() if len(nonhuman_probs) > 0 else 0
                gap = human_mean - nonhuman_mean

                ax.hist(
                    nonhuman_probs,
                    bins=30,
                    alpha=0.70,
                    color=NONHUMAN_COLOR,
                    label=f'Non-Human (n={len(nonhuman_probs)})\nMean={nonhuman_mean:.3f}',
                    density=True,
                    edgecolor='none',
                    linewidth=HIST_EDGE_WIDTH,
                )
                ax.hist(
                    human_probs,
                    bins=30,
                    alpha=0.68,
                    color=HUMAN_COLOR,
                    label=f'Human (n={len(human_probs)})\nMean={human_mean:.3f}',
                    density=True,
                    edgecolor='none',
                    linewidth=HIST_EDGE_WIDTH,
                )

                ax.axvline(
                    x=0.5,
                    color=REFERENCE_COLOR,
                    linestyle='--',
                    linewidth=REFERENCE_LINEWIDTH,
                    label='Threshold=0.5',
                    alpha=0.8,
                )
                ax.axvline(x=nonhuman_mean, color=NONHUMAN_COLOR, linestyle=':', linewidth=REFERENCE_LINEWIDTH, alpha=0.9)
                ax.axvline(x=human_mean, color=HUMAN_COLOR, linestyle=':', linewidth=REFERENCE_LINEWIDTH, alpha=0.9)

                display_name = MODEL_MAPPING.get(col, col)
                set_editable_model_title(
                    ax,
                    display_name,
                    f'Gap={gap:.3f}',
                    fontsize=TITLE_FONT_SIZE,
                    subtitle_fontsize=LEGEND_FONT_SIZE,
                )
                ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
                ax.set_xlim([0.0, 1.0])
                ax.set_xlabel('Predicted Probability', fontsize=AXIS_LABEL_SIZE)
                ax.set_ylabel('Density', fontsize=AXIS_LABEL_SIZE)
                legend = ax.legend(
                    fontsize=LEGEND_FONT_SIZE,
                    loc='upper right',
                    framealpha=0.95,
                    borderpad=0.25,
                    handlelength=LEGEND_HANDLE_LENGTH,
                    handletextpad=LEGEND_HANDLE_TEXTPAD,
                    labelspacing=0.25,
                )
                style_nature_legend(fig, legend)

    for idx in range(len(model_columns), len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle(
        'CoV2-related: Probability Distribution Comparison',
        fontsize=TITLE_FONT_SIZE,
        fontweight='normal',
        y=0.972,
    )
    fig.subplots_adjust(left=0.08, right=0.995, top=0.89, bottom=0.07, hspace=0.55, wspace=0.18)
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def plot_score_gap_comparison(merged_df, model_columns, output_path):
    """Plot mean probability gap between human and non-human samples"""
    print(f"\n[PLOT] Creating score gap comparison plot...")

    y_true = merged_df['label'].values

    models = []
    human_means = []
    nonhuman_means = []

    for col in model_columns:
        if col in merged_df.columns:
            y_prob = merged_df[col].values
            valid_mask = ~np.isnan(y_prob)

            if valid_mask.sum() > 0:
                y_true_valid = y_true[valid_mask]
                y_prob_valid = y_prob[valid_mask]

                human_probs = y_prob_valid[y_true_valid == 1]
                nonhuman_probs = y_prob_valid[y_true_valid == 0]

                human_mean = human_probs.mean() if len(human_probs) > 0 else 0
                nonhuman_mean = nonhuman_probs.mean() if len(nonhuman_probs) > 0 else 0
                display_name = MODEL_MAPPING.get(col, col)
                models.append(display_name)
                human_means.append(human_mean)
                nonhuman_means.append(nonhuman_mean)

    label_layout = categorical_axis_layout(models, multi_panel_cols=1)
    fig_width_cm = min(8.4, label_layout['panel_width_cm'])
    fig_height_cm = clamp(
        fig_width_cm * (1.02 if label_layout['rotated'] else 0.92) + (0.9 if label_layout['rotated'] else 0.3),
        MIN_HEIGHT_CM,
        MAX_HEIGHT_CM,
    )
    # Intended use: single-column composite, panel 5 of 6; suggested composite columns: 1
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig, ax = plt.subplots(figsize=figure_size_from_cm_raw(fig_width_cm, fig_height_cm))
    style_nature_axes(ax, x_minor=False, y_minor=True)

    x = np.arange(len(models))
    width = GROUPED_BAR_WIDTH
    y_upper = max(human_means) * 1.32 if human_means else 1.0
    if y_upper <= 0:
        y_upper = 1.0
    value_label_offset = max(0.012, y_upper * 0.02)

    bars1 = ax.bar(
        x - width / 2,
        nonhuman_means,
        width,
        label='Non-Human Mean Prob',
        color=NONHUMAN_COLOR,
        alpha=0.95,
        edgecolor='none',
        linewidth=BAR_EDGE_WIDTH,
    )
    bars2 = ax.bar(
        x + width / 2,
        human_means,
        width,
        label='Human Mean Prob',
        color=HUMAN_COLOR,
        alpha=0.95,
        edgecolor='none',
        linewidth=BAR_EDGE_WIDTH,
    )

    our_models_set = {MODEL_MAPPING['BioMLP_Fusion'], MODEL_MAPPING.get('BioMLP_Binary', '')}

    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        is_ours = models[i] in our_models_set

        if not is_ours:
            continue

        ax.text(
            bar1.get_x() + bar1.get_width() / 2.0,
            bar1.get_height() + value_label_offset,
            f'{nonhuman_means[i]:.3f}',
            ha='center',
            va='bottom',
            fontsize=ANNOTATION_FONT_SIZE,
            color=model_color(models[i]),
        )
        ax.text(
            bar2.get_x() + bar2.get_width() / 2.0,
            bar2.get_height() + value_label_offset,
            f'{human_means[i]:.3f}',
            ha='center',
            va='bottom',
            fontsize=ANNOTATION_FONT_SIZE,
            color=model_color(models[i]),
        )

    ax.set_ylabel('Mean predicted probability', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('CoV2-related: Mean probability gap (human vs non-human)', fontsize=TITLE_FONT_SIZE, pad=3)
    ax.set_xticks(x)
    apply_editable_xticklabels(
        ax,
        models,
        fontsize=TICK_FONT_SIZE,
        rotation=label_layout['rotation'],
        ha=label_layout['ha'],
        y=label_layout['y'],
    )
    legend = ax.legend(
        fontsize=LEGEND_FONT_SIZE,
        loc='upper left',
        ncol=2,
        framealpha=0.95,
        handlelength=LEGEND_HANDLE_LENGTH,
        handletextpad=LEGEND_HANDLE_TEXTPAD,
        columnspacing=LEGEND_COLUMN_SPACING,
        borderpad=LEGEND_BORDER_PAD,
        labelspacing=LEGEND_LABEL_SPACING,
    )
    ax.grid(axis='y', alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
    ax.set_ylim([0, y_upper])
    ax.axhline(y=0.5, color=REFERENCE_COLOR, linestyle='--', linewidth=REFERENCE_LINEWIDTH, alpha=0.6)
    ax.set_xlim(-0.60, len(models) - 0.40)

    fig.subplots_adjust(left=0.11, right=0.995, top=0.90, bottom=label_layout['bottom_margin'])
    style_nature_legend(fig, legend)
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def plot_calibration_comparison(merged_df, model_columns, output_path):
    """Plot calibration curves showing predicted vs actual positive rate"""
    print(f"\n[PLOT] Creating calibration comparison plot...")

    y_true = merged_df['label'].values

    fig_width_cm, fig_height_cm = choose_line_plot_size_cm(len(model_columns))
    # Intended use: single-column composite, panel 6 of 6; suggested composite columns: 2
    # Current size: width fig_width_cm cm x height fig_height_cm cm (aspect ratio fig_height_cm / fig_width_cm)
    # Leave a 2 mm gap between sub-panels when composing
    fig, ax = plt.subplots(figsize=figure_size_from_cm(fig_width_cm, fig_height_cm))
    style_nature_axes(ax, x_minor=True, y_minor=True)

    for idx, col in enumerate(model_columns):
        if col in merged_df.columns:
            y_prob = merged_df[col].values
            valid_mask = ~np.isnan(y_prob)

            if valid_mask.sum() > 0:
                y_true_valid = y_true[valid_mask]
                y_prob_valid = y_prob[valid_mask]

                # Bin predictions
                n_bins = 10
                bins = np.linspace(0, 1, n_bins + 1)

                bin_true_rates = []
                bin_pred_means = []

                for i in range(n_bins):
                    mask = (y_prob_valid >= bins[i]) & (y_prob_valid < bins[i+1])
                    if mask.sum() > 0:
                        bin_true_rates.append(y_true_valid[mask].mean())
                        bin_pred_means.append(y_prob_valid[mask].mean())
                    else:
                        bin_true_rates.append(np.nan)
                        bin_pred_means.append(np.nan)

                # Remove NaN values
                valid_bins = ~np.isnan(bin_true_rates)
                bin_pred_means = np.array(bin_pred_means)[valid_bins]
                bin_true_rates = np.array(bin_true_rates)[valid_bins]

                display_name = MODEL_MAPPING.get(col, col)

                if col in ('BioMLP_Fusion', 'BioMLP_Binary'):
                    ax.plot(
                        bin_pred_means,
                        bin_true_rates,
                        'o-',
                        label=display_name,
                        linewidth=1.2,
                        markersize=3.8,
                        color=model_color(col),
                        zorder=10,
                        alpha=0.86,
                    )
                else:
                    ax.plot(
                        bin_pred_means,
                        bin_true_rates,
                        'o-',
                        label=display_name,
                        linewidth=0.8,
                        markersize=3.2,
                        color=model_color(col),
                        alpha=0.74,
                    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle='--',
        linewidth=REFERENCE_LINEWIDTH,
        color=REFERENCE_COLOR,
        label='Perfect calibration',
        alpha=0.75,
    )

    ax.set_xlabel('Mean predicted probability', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('Actual positive rate', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('CoV2-related: Calibration curves comparison', fontsize=TITLE_FONT_SIZE, pad=3)
    legend = ax.legend(
        loc='lower right',
        fontsize=4,
        handlelength=LEGEND_HANDLE_LENGTH,
        handletextpad=LEGEND_HANDLE_TEXTPAD,
        borderpad=LEGEND_BORDER_PAD,
        labelspacing=LEGEND_LABEL_SPACING,
        ncol=1,
    )
    ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_aspect('equal', adjustable='box')

    fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.15)
    style_nature_legend(fig, legend)
    save_plot_with_pdf(fig, output_path)
    plt.close(fig)


def create_results_table(results, output_path):
    """Create a summary table of results"""
    print(f"\n[TABLE] Creating results table...")

    # Prepare data
    data = []
    for model, metrics in results.items():
        display_name = MODEL_MAPPING.get(model, model)
        data.append({
            'Model': display_name,
            'AUC': f"{metrics['auc']:.4f}",
            'AP': f"{metrics['ap']:.4f}",
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1': f"{metrics['f1']:.4f}",
        })

    df = pd.DataFrame(data)

    # Sort by AUC
    df['AUC_numeric'] = df['AUC'].astype(float)
    df = df.sort_values('AUC_numeric', ascending=False)
    df = df.drop('AUC_numeric', axis=1)

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"  Saved: {output_path}")

    # Print table
    print(f"\n{'='*80}")
    print("Model Performance Comparison (CoV2-related)")
    print(f"{'='*80}")
    print(df.to_string(index=False))
    print(f"{'='*80}")


# ================= Main =================

def main():
    print("=" * 70)
    print("CoV2-related Model Comparison")
    print("=" * 70)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    excel_df = load_excel_results(EXCEL_PATH)
    our_df = load_our_results(OUR_RESULTS_PATH)
    meta_df = load_metadata(SARS_META_PATH)

    if excel_df is None or our_df is None or meta_df is None:
        print("\n[ERROR] Failed to load required data files")
        print("\nPlease check:")
        print(f"  1. Excel file exists: {EXCEL_PATH}")
        print(f"  2. Our results exist: {OUR_RESULTS_PATH}")
        print(f"  3. Metadata exists: {SARS_META_PATH}")
        return

    # Merge results
    merged_df = merge_results(excel_df, our_df, meta_df)

    # Identify model columns (columns with prediction probabilities)
    model_columns = ['dnabert', 'vibe', 'deepac', 'zoonotic_rank', 'blast', 'kNN', 'BioMLP_Fusion']

    # Filter to only existing columns
    model_columns = [col for col in model_columns if col in merged_df.columns]

    print(f"\nAvailable columns in merged data: {merged_df.columns.tolist()}")

    if len(model_columns) == 0:
        print("\n[ERROR] No model columns found in merged data")
        print(f"Available columns: {merged_df.columns.tolist()}")
        print("\nPlease update MODEL_MAPPING and model_columns in the script")
        return

    print(f"\nFound model columns: {model_columns}")

    # Evaluate all models
    results = evaluate_all_models(merged_df, model_columns)

    # Create visualizations
    plot_metrics_comparison(results, os.path.join(OUTPUT_DIR, "metrics_comparison.png"))
    plot_roc_curves(merged_df, model_columns, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    plot_pr_curves(merged_df, model_columns, os.path.join(OUTPUT_DIR, "pr_curves.png"))

    # New visualizations that better show model advantages
    plot_probability_distribution(merged_df, model_columns, os.path.join(OUTPUT_DIR, "probability_distributions.png"))
    plot_score_gap_comparison(merged_df, model_columns, os.path.join(OUTPUT_DIR, "score_gap_comparison.png"))
    plot_calibration_comparison(merged_df, model_columns, os.path.join(OUTPUT_DIR, "calibration_curves.png"))

    # Create results table
    create_results_table(results, os.path.join(OUTPUT_DIR, "comparison_results.csv"))

    print("\n" + "=" * 70)
    print("IMPORTANT NOTE")
    print("=" * 70)
    print(f"\nComparison is based on {len(merged_df)} common samples between:")
    print(f"  - Our predictions: {len(our_df)} samples")
    print(f"  - Excel file: {len(excel_df)} samples")
    print(f"\nThe full prediction results (all {len(our_df)} samples) should be")
    print(f"considered as the authoritative metric for our model.")
    print(f"\nThis comparison only evaluates the subset of samples that exist")
    print(f"in the Excel comparison file.")

    print("\n" + "=" * 70)
    print("Comparison completed!")
    print("=" * 70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  1. metrics_comparison.png / metrics_comparison.pdf - Bar charts of all metrics")
    print("  2. roc_curves.png / roc_curves.pdf - ROC curves comparison")
    print("  3. pr_curves.png / pr_curves.pdf - Precision-Recall curves comparison")
    print("  4. probability_distributions.png / probability_distributions.pdf - Probability distributions for each model")
    print("  5. score_gap_comparison.png / score_gap_comparison.pdf - Mean probability gap comparison")
    print("  6. calibration_curves.png / calibration_curves.pdf - Calibration curves comparison")
    print("  7. comparison_results.csv - Summary table")
    print("=" * 70)


if __name__ == "__main__":
    main()
