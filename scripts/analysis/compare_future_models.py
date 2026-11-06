# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


Compare all future data prediction results across different models
Compares our EVHost model with baseline models (BERT-infect, DeePac_vir, zoonotic rank)
and traditional methods (BLAST, kNN)
Figures generated:
  - metrics_comparison_auc.png/.pdf
  - metrics_comparison_f1.png/.pdf
  - metrics_comparison_precision.png/.pdf
  - metrics_comparison_recall.png/.pdf
  - roc_curves.png/.pdf
  - pr_curves.png/.pdf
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
# 1. Load EVHost predictions and external baseline model outputs.
# 2. Compute future-set metrics, curves, and per-model comparisons.
# 3. Save comparison tables and figures.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import offset_copy
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)

from evhost.plotting import (
    figure_size_from_cm,
    figure_size_from_cm_raw,
    save_plot_with_pdf,
    setup_publication_style,
    get_style_constants,
    MODEL_COLORS,
    style_axis
)

from evhost import common_subset

# ================= Configuration =================
# Paths
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
EXCEL_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/all_future_data_compare.xlsx")
OUR_RESULTS_PATH = os.path.join(CONFIG["output_root"], "results_future_pu_meanpool_fusion_biomlp/all_future_predictions.csv")
BINARY_RESULTS_PATH = os.path.join(CONFIG["output_root"], "results_future_binary_fusion_unified_biomlp/all_future_predictions.csv")
METADATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")

# Output directory
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "compare_results/all_future_comparison")

# Model name mapping (short name in Excel -> full display name)
# Evaluation thresholds and model display mappings used in comparison figures.
MODEL_MAPPING = {
    'dnabert': 'BERT-infect DNABERT',
    'vibe': 'BERT-infect VIBE',
    'deepac': 'DeePac_vir',
    'zoonotic_rank': 'zoonotic rank',
    'blast': 'BLAST',
    'kNN': 'kNN',
    'BioMLP_Fusion': 'EVHost (PU)',
    'BioMLP_Binary': 'EVHost (Binary)',
}

# Threshold for binary classification
THRESHOLD = 0.5

# Setup publication style and get style constants
setup_publication_style(base_font_size=6)
style_constants = get_style_constants()

# Extract commonly used constants
SINGLE_COLUMN_CM = 8.9
DOUBLE_COLUMN_CM = 18.3
FULL_WIDTH_CM = 24.0
BASE_FONT_SIZE = style_constants['BASE_FONT_SIZE']
TICK_FONT_SIZE = style_constants['TICK_FONT_SIZE']
AXIS_LABEL_SIZE = style_constants['AXIS_LABEL_SIZE']
TITLE_FONT_SIZE = style_constants['TITLE_FONT_SIZE']
LEGEND_FONT_SIZE = style_constants['LEGEND_FONT_SIZE']
ANNOTATION_FONT_SIZE = style_constants['ANNOTATION_FONT_SIZE']
AXIS_LINEWIDTH = style_constants['AXIS_LINEWIDTH']
MAJOR_TICK_WIDTH = style_constants['MAJOR_TICK_WIDTH']
MINOR_TICK_WIDTH = style_constants['MINOR_TICK_WIDTH']
MAJOR_TICK_LENGTH = style_constants['MAJOR_TICK_LENGTH']
MINOR_TICK_LENGTH = style_constants['MINOR_TICK_LENGTH']
GRID_LINEWIDTH = style_constants['GRID_LINEWIDTH']
TEXT_COLOR = style_constants['TEXT_COLOR']
GRID_ALPHA = style_constants['GRID_ALPHA']
OUR_MODEL_COLOR = MODEL_COLORS['BioMLP_Fusion']
OUR_BINARY_COLOR = MODEL_COLORS['BioMLP_Binary']

DISPLAY_MODEL_COLORS = {
    MODEL_MAPPING.get(key, key): value for key, value in MODEL_COLORS.items()
}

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


# Clamp step used by this workflow.
def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


# Choose bar figure width cm step used by this workflow.
def choose_bar_figure_width_cm(num_items, max_label_chars=0, multi_panel_cols=1):
    width_cm = 5.8 if num_items <= 5 else 7.4
    if max_label_chars >= 12 or multi_panel_cols >= 2:
        width_cm = max(width_cm, 8.0)
    if num_items >= 8 or max_label_chars >= 18:
        width_cm = max(width_cm, 9.5)
    return clamp(width_cm, 5.0, 9.5)


# Choose line figure width cm step used by this workflow.
def choose_line_figure_width_cm(num_series):
    width_cm = 5.7 if num_series <= 3 else 6.8
    if num_series >= 6:
        width_cm = 7.8
    return clamp(width_cm, 5.0, 9.2)
# Categorical axis layout step used by this workflow.
def categorical_axis_layout(labels, *, multi_panel_cols=1):
    labels = [str(label) for label in labels]
    max_label_chars = max((len(label) for label in labels), default=0)
    rotate = len(labels) >= 5 or max_label_chars >= 11
    width_cm = choose_bar_figure_width_cm(len(labels), max_label_chars, multi_panel_cols)
    return {
        'width_cm': width_cm,
        'rotation': 45 if rotate else 0,
        'ha': 'right' if rotate else 'center',
        'label_y': -0.060 if rotate else -0.038,
        'bottom': 0.28 if rotate else 0.16,
        'rotated': rotate,
    }


# Model color step used by this workflow.
def model_color(model_identifier):
    return MODEL_COLORS.get(model_identifier, DISPLAY_MODEL_COLORS.get(model_identifier, '#999999'))


# Style nature legend step used by this workflow.
def style_nature_legend(fig, legend):
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_linewidth(AXIS_LINEWIDTH)
    frame.set_edgecolor(TEXT_COLOR)
    frame.set_facecolor('white')
    frame.set_alpha(0.95)
    style_editable_legend(fig, legend)


# Draw editable subscript text step used by this workflow.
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
    subscript_scale=0.68,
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

    main_fp = FontProperties(size=fontsize, weight=fontweight)
    sub_size = fontsize * subscript_scale
    sub_fp = FontProperties(size=sub_size, weight=fontweight)
    tail_fp = FontProperties(size=fontsize, weight=fontweight)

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


# Apply editable xticklabels step used by this workflow.
def apply_editable_xticklabels(ax, labels, *, fontsize=TICK_FONT_SIZE, rotation=0, color=TEXT_COLOR, y=-0.055, ha='center'):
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


# Style editable legend step used by this workflow.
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
# Load model results from Excel file.
def load_excel_results(excel_path):
    """Load model results from Excel file"""
    print(f"\n[LOAD] Loading Excel results from: {excel_path}")

    if not os.path.exists(excel_path):
        print(f"  [ERROR] Excel file not found: {excel_path}")
        return None

    try:
        xl = pd.ExcelFile(excel_path)
        print(f"  Found sheets: {xl.sheet_names}")

        df = pd.read_excel(excel_path, sheet_name=0)
        print(f"  Loaded sheet: {xl.sheet_names[0]}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.columns.tolist()}")

        return df
    except Exception as e:
        print(f"  [ERROR] Failed to load Excel: {e}")
        return None


# Load our model's predictions.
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


# Load metadata for labels.
def load_metadata(meta_path):
    """Load metadata for labels"""
    print(f"\n[LOAD] Loading metadata from: {meta_path}")

    if not os.path.exists(meta_path):
        print(f"  [ERROR] Metadata file not found: {meta_path}")
        return None

    df = pd.read_csv(meta_path, sep='\t', skiprows=4, encoding='latin-1')

    if 'Accession' in df.columns:
        df = df.rename(columns={'Accession': 'ID'})

    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")

    return df


# Merge all results by ID.
def merge_results(excel_df, our_df, meta_df, binary_df=None):
    """Attach baseline scores to the EVHost predictions.

    The merged frame is anchored on the EVHost predictions so that each
    post-2018 sequence is represented once, and baseline scores are attached
    through the matching chain implemented in :mod:`evhost.common_subset`.
    Matching on ``virus_ID`` alone silently drops the rows whose accession is
    stored in ``refseq.id``, which is roughly a third of the comparison table.
    """
    print(f"\n[MERGE] Merging results...")
    print(f"  Excel samples: {len(excel_df)}")
    print(f"  Our predictions: {len(our_df)}")

    merged = common_subset.build_common_subset(
        our_df=our_df,
        excel_df=excel_df,
        binary_df=binary_df,
        id_column="ID",
    )

    label = pd.to_numeric(merged["label"], errors="coerce")
    print(f"  Merged shape: {merged.shape}")
    print(f"  Valid labels: {int(label.notna().sum())}")
    print(f"  Label distribution: Human={int(label.fillna(0).sum())}, "
          f"Non-Human={int((label == 0).sum())}")

    print(f"\n  [INFO] Valid prediction counts per model:")
    for col in common_subset.MODEL_COLUMNS:
        if col in merged.columns:
            n_valid = int(pd.to_numeric(merged[col], errors="coerce").notna().sum())
            print(f"    {col}: {n_valid}/{len(merged)}")

    common = common_subset.common_mask(merged)
    print(f"\n  Common comparable subset (every model scored): {int(common.sum())} rows")

    y_true_ours = pd.to_numeric(merged["true_label"], errors="coerce")
    y_prob_ours = pd.to_numeric(merged["BioMLP_Fusion"], errors="coerce")
    valid_mask = y_true_ours.notna() & y_prob_ours.notna()
    if valid_mask.sum() > 0 and len(np.unique(y_true_ours[valid_mask])) > 1:
        auc_ours = roc_auc_score(y_true_ours[valid_mask], y_prob_ours[valid_mask])
        print(f"  [VERIFY] Our PU model AUC using true_label: {auc_ours:.4f} "
              f"(n={int(valid_mask.sum())})")

    return merged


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


# Evaluate all models on common samples where all models have predictions.
def evaluate_all_models(merged_df, model_columns):
    """Evaluate all models on common samples where all models have predictions"""
    print(f"\n[EVAL] Evaluating all models on common samples...")

    # Get labels and ensure they are clean binary values
    y_true_raw = merged_df['label'].values

    # Convert to numeric and handle any non-numeric values
    y_true = pd.to_numeric(y_true_raw, errors='coerce')

    # Ensure binary labels (0 or 1) - convert valid values, keep NaN as NaN
    y_true = np.where(np.isnan(y_true), np.nan, y_true.astype(int))

    print(f"  Total samples: {len(y_true)}")
    valid_labels = ~np.isnan(y_true)
    print(f"  Valid labels: {valid_labels.sum()}")
    if valid_labels.sum() > 0:
        print(f"  Label distribution: Human={int(y_true[valid_labels].sum())}, Non-Human={int((1-y_true[valid_labels]).sum())}")

    # First pass: count valid predictions for each model
    print(f"\n  [INFO] Valid prediction counts per model:")
    for col in model_columns:
        if col in merged_df.columns:
            y_prob_raw = merged_df[col].values
            y_prob = pd.to_numeric(y_prob_raw, errors='coerce')
            pred_valid = ~np.isnan(y_prob)
            pred_nan = np.isnan(y_prob)
            print(f"    {col}: {pred_valid.sum()} valid, {pred_nan.sum()} NaN / {len(y_prob)} total")

    # Find common samples where ALL models have valid predictions
    print(f"\n  [INFO] Finding common samples where all models have predictions...")
    common_mask = valid_labels.copy()  # Start with valid labels

    for col in model_columns:
        if col in merged_df.columns:
            y_prob_raw = merged_df[col].values
            y_prob = pd.to_numeric(y_prob_raw, errors='coerce')
            pred_valid = ~np.isnan(y_prob)
            common_mask = common_mask & pred_valid

    print(f"  Common samples with all predictions: {common_mask.sum()}")

    if common_mask.sum() == 0:
        print(f"  [ERROR] No common samples found where all models have predictions!")
        return {}

    # Get common labels
    y_true_common = y_true[common_mask].astype(int)
    n_human_common = (y_true_common == 1).sum()
    n_nonhuman_common = (y_true_common == 0).sum()
    print(f"  Common sample distribution: {n_human_common} human, {n_nonhuman_common} non-human")

    results = {}

    # Evaluate each model on the common samples
    for col in model_columns:
        if col in merged_df.columns:
            y_prob_raw = merged_df[col].values
            y_prob = pd.to_numeric(y_prob_raw, errors='coerce')

            # Extract predictions for common samples
            y_prob_common = y_prob[common_mask]

            # Evaluate
            metrics = evaluate_model(y_true_common, y_prob_common, THRESHOLD)
            results[col] = metrics

            print(f"  {col}: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}, Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")
        else:
            print(f"  {col}: Column not found")

    # For our model, also check if using true_label gives different results
    if 'BioMLP_Fusion' in model_columns and 'BioMLP_Fusion' in merged_df.columns and 'true_label' in merged_df.columns:
        print(f"\n  [VERIFY] Checking our model with true_label...")
        y_true_ours_raw = merged_df['true_label'].values
        y_true_ours = pd.to_numeric(y_true_ours_raw, errors='coerce')
        y_true_ours = np.where(np.isnan(y_true_ours), np.nan, y_true_ours.astype(int))

        # Check on common samples
        y_true_ours_common = y_true_ours[common_mask]
        y_prob_ours = pd.to_numeric(merged_df['BioMLP_Fusion'].values, errors='coerce')
        y_prob_ours_common = y_prob_ours[common_mask]

        # Check if labels match
        label_match = (y_true_common == y_true_ours_common).sum()
        print(f"  Label consistency: {label_match}/{len(y_true_common)} match ({label_match/len(y_true_common)*100:.1f}%)")

        if label_match < len(y_true_common):
            print(f"  [WARNING] {len(y_true_common) - label_match} label mismatches detected!")
            # Evaluate with true_label
            metrics_ours = evaluate_model(y_true_ours_common.astype(int), y_prob_ours_common, THRESHOLD)
            print(f"  BioMLP_Fusion (using true_label): AUC={metrics_ours['auc']:.4f}, F1={metrics_ours['f1']:.4f}")

    return results




# Plot separate bar charts comparing metrics across models.
def plot_metrics_comparison(results, output_path):
    """Plot separate bar charts comparing metrics across models"""
    print(f"\n[PLOT] Creating separate metrics comparison plots...")

    # Prepare data
    models = []
    model_keys = []
    metrics_data = {
        'AUC': [],
        'F1': [],
        'Precision': [],
        'Recall': [],
    }

    for model, metrics in results.items():
        model_keys.append(model)
        display_name = MODEL_MAPPING.get(model, model)
        models.append(display_name)
        metrics_data['AUC'].append(metrics['auc'])
        metrics_data['F1'].append(metrics['f1'])
        metrics_data['Precision'].append(metrics['precision'])
        metrics_data['Recall'].append(metrics['recall'])

    metric_names = ['AUC', 'F1', 'Precision', 'Recall']
    output_root, output_ext = os.path.splitext(output_path)
    label_layout = categorical_axis_layout(models)

    for idx, metric_name in enumerate(metric_names):




        fig, ax = plt.subplots(
            figsize=figure_size_from_cm(label_layout['width_cm'], 6.2 if label_layout['rotated'] else 5.9)
        )
        values = metrics_data[metric_name]
        colors = []
        for i, model_key in enumerate(model_keys):
            if model_key == 'BioMLP_Fusion':
                colors.append(OUR_MODEL_COLOR)
            elif model_key == 'BioMLP_Binary':
                colors.append(OUR_BINARY_COLOR)
            else:
                colors.append(model_color(model_key))

        bars = ax.bar(
            range(len(models)),
            values,
            color=colors,
            alpha=0.90,
            edgecolor='none',
            linewidth=0.0,
            width=0.76,
        )

        style_axis(ax)
        ax.set_ylabel(metric_name, fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
        ax.set_xticks(range(len(models)))
        apply_editable_xticklabels(
            ax,
            models,
            fontsize=TICK_FONT_SIZE,
            rotation=label_layout['rotation'],
            color=TEXT_COLOR,
            y=label_layout['label_y'],
            ha=label_layout['ha'],
        )
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH, color=TEXT_COLOR)

        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.012,
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=ANNOTATION_FONT_SIZE,
                fontweight='normal',
                color=TEXT_COLOR,
            )

        fig.suptitle(
            f'All Future Data: {metric_name} comparison',
            fontsize=TITLE_FONT_SIZE,
            fontweight='normal',
            y=0.97,
            color=TEXT_COLOR,
        )
        fig.subplots_adjust(left=0.12, right=0.995, top=0.88, bottom=label_layout['bottom'])

        metric_slug = metric_name.lower()
        metric_output_path = f"{output_root}_{metric_slug}{output_ext}"
        save_plot_with_pdf(metric_output_path)
        plt.close(fig)


# Plot ROC curves for all models.
def plot_roc_curves(merged_df, model_columns, output_path):
    """Plot ROC curves for all models"""
    print(f"\n[PLOT] Creating ROC curves...")

    y_true = pd.to_numeric(merged_df['label'].values, errors='coerce')





    fig, ax = plt.subplots(figsize=figure_size_from_cm_raw(choose_line_figure_width_cm(len(model_columns)), 5.9))

    for idx, col in enumerate(model_columns):
        if col in merged_df.columns:
            y_prob = pd.to_numeric(merged_df[col].values, errors='coerce')

            # Create valid mask for both labels and predictions
            label_valid = ~np.isnan(y_true)
            pred_valid = ~np.isnan(y_prob)
            valid_mask = label_valid & pred_valid

            if valid_mask.sum() > 0 and len(np.unique(y_true[valid_mask])) > 1:
                fpr, tpr, _ = roc_curve(y_true[valid_mask], y_prob[valid_mask])
                auc = roc_auc_score(y_true[valid_mask], y_prob[valid_mask])

                display_name = MODEL_MAPPING.get(col, col)
                ax.plot(
                    fpr,
                    tpr,
                    label=f'{display_name} (AUC={auc:.3f})',
                    linewidth=0.95 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 0.68,
                    color=model_color(col),
                    alpha=0.76 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 0.62,
                    zorder=5 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 3,
                )

    ax.plot([0, 1], [0, 1], linestyle='--', linewidth=0.7, label='Random (AUC=0.500)', alpha=0.6, color=TEXT_COLOR)
    ax.set_xlabel('False positive rate', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('True positive rate', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('All Future Data: ROC curves comparison', fontsize=TITLE_FONT_SIZE, fontweight='normal', pad=4)
    legend = ax.legend(
        loc='lower right',
        fontsize=4,
        framealpha=0.95,
        edgecolor=TEXT_COLOR,
        handlelength=1.0,
        handletextpad=0.5,
        ncol=1,
    )
    ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH, color=TEXT_COLOR)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_aspect('equal', adjustable='box')
    style_axis(ax)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.92, bottom=0.15)
    style_nature_legend(fig, legend)
    save_plot_with_pdf(output_path)
    plt.close()


# Plot Precision-Recall curves for all models.
def plot_pr_curves(merged_df, model_columns, output_path):
    """Plot Precision-Recall curves for all models"""
    print(f"\n[PLOT] Creating PR curves...")

    y_true = pd.to_numeric(merged_df['label'].values, errors='coerce')





    fig, ax = plt.subplots(figsize=figure_size_from_cm_raw(choose_line_figure_width_cm(len(model_columns)), 5.9))

    for idx, col in enumerate(model_columns):
        if col in merged_df.columns:
            y_prob = pd.to_numeric(merged_df[col].values, errors='coerce')

            # Create valid mask for both labels and predictions
            label_valid = ~np.isnan(y_true)
            pred_valid = ~np.isnan(y_prob)
            valid_mask = label_valid & pred_valid

            if valid_mask.sum() > 0 and len(np.unique(y_true[valid_mask])) > 1:
                precision, recall, _ = precision_recall_curve(y_true[valid_mask], y_prob[valid_mask])
                ap = average_precision_score(y_true[valid_mask], y_prob[valid_mask])

                display_name = MODEL_MAPPING.get(col, col)
                ax.plot(
                    recall,
                    precision,
                    label=f'{display_name} (AP={ap:.3f})',
                    linewidth=1.15 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 0.80,
                    color=model_color(col),
                    alpha=0.86 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 0.72,
                    zorder=5 if col in ('BioMLP_Fusion', 'BioMLP_Binary') else 3,
                )

    ax.set_xlabel('Recall', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('Precision', fontsize=AXIS_LABEL_SIZE)
    ax.set_title('All Future Data: precision-recall curves comparison', fontsize=TITLE_FONT_SIZE, fontweight='normal', pad=4)
    legend = ax.legend(
        loc='lower right',
        fontsize=4,
        framealpha=0.95,
        edgecolor=TEXT_COLOR,
        handlelength=1.0,
        handletextpad=0.5,
        ncol=1,
    )
    ax.grid(alpha=GRID_ALPHA, linestyle='--', linewidth=GRID_LINEWIDTH, color=TEXT_COLOR)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_aspect('equal', adjustable='box')
    style_axis(ax)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.92, bottom=0.15)
    style_nature_legend(fig, legend)
    save_plot_with_pdf(output_path)
    plt.close()


# Create a summary table of results.
def create_results_table(results, output_path):
    """Create a summary table of results"""
    print(f"\n[TABLE] Creating results table...")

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
    print("Model Performance Comparison (All Future Data)")
    print(f"{'='*80}")
    print(df.to_string(index=False))
    print(f"{'='*80}")


def main():
    """Run model comparison and generate the retained release figures."""
    print("=" * 70)
    print("All Future Data Model Comparison")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    excel_df = load_excel_results(EXCEL_PATH)
    our_df = load_our_results(OUR_RESULTS_PATH)
    meta_df = load_metadata(METADATA_PATH)

    binary_df = None
    if os.path.exists(BINARY_RESULTS_PATH):
        binary_df = load_our_results(BINARY_RESULTS_PATH)
        if binary_df is not None:
            print(f"  Binary model predictions loaded: {len(binary_df)} samples")
    else:
        print(f"  [INFO] Binary results not found, skipping: {BINARY_RESULTS_PATH}")

    if excel_df is None or our_df is None or meta_df is None:
        print("\n[ERROR] Failed to load required data files")
        print("\nPlease check:")
        print(f"  1. Excel file exists: {EXCEL_PATH}")
        print(f"  2. Our results exist: {OUR_RESULTS_PATH}")
        print(f"  3. Metadata exists: {METADATA_PATH}")
        return

    merged_df = merge_results(excel_df, our_df, meta_df, binary_df)
    model_columns = [
        "dnabert",
        "vibe",
        "deepac",
        "zoonotic_rank",
        "blast",
        "kNN",
        "BioMLP_Fusion",
        "BioMLP_Binary",
    ]
    model_columns = [col for col in model_columns if col in merged_df.columns]

    print(f"\nAvailable columns in merged data: {merged_df.columns.tolist()}")
    print(f"\nFound model columns: {model_columns}")

    if not model_columns:
        print("\n[ERROR] No model columns found")
        return

    debug_output = os.path.join(OUTPUT_DIR, "merged_data_debug.csv")
    debug_cols = ["virus_ID"] if "virus_ID" in merged_df.columns else [merged_df.columns[0]]
    debug_cols.extend(["label", "true_label"] if "true_label" in merged_df.columns else ["label"])
    debug_cols.extend(model_columns)
    merged_df[debug_cols].to_csv(debug_output, index=False)
    print(f"\n[DEBUG] Saved merged data to: {debug_output}")

    results = evaluate_all_models(merged_df, model_columns)
    plot_metrics_comparison(results, os.path.join(OUTPUT_DIR, "metrics_comparison.png"))
    plot_roc_curves(merged_df, model_columns, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    plot_pr_curves(merged_df, model_columns, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    create_results_table(results, os.path.join(OUTPUT_DIR, "comparison_results.csv"))

    print("\n" + "=" * 70)
    print("Comparison completed!")
    print("=" * 70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  1. metrics_comparison_auc.png / .pdf - AUC bar chart")
    print("  2. metrics_comparison_f1.png / .pdf - F1 bar chart")
    print("  3. metrics_comparison_precision.png / .pdf - Precision bar chart")
    print("  4. metrics_comparison_recall.png / .pdf - Recall bar chart")
    print("  5. roc_curves.png / roc_curves.pdf - ROC curves comparison")
    print("  6. pr_curves.png / pr_curves.pdf - Precision-Recall curves comparison")
    print("  7. comparison_results.csv - Summary table")
    print("=" * 70)


if __name__ == "__main__":
    main()

