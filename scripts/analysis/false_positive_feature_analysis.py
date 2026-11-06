#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


FP Genomic Feature Analysis
============================
Analyze which genomic features drive the model's false-positive predictions.

Analyses:
  1. Permutation Feature Importance - which feature groups matter most
  2. Positive vs Negative Feature Comparison - statistical tests + effect sizes

Inputs:
  - all_future_predictions.csv   (ID, true_label, pred, prob_human)
  - future_features_with_ids.pkl (future feature cache)
  - sars_features_with_ids.pkl   (SARS feature cache)
  - influenza_features_with_ids.pkl (Influenza feature cache)
  - evhost_best.pt (public EVHost classifier checkpoint)
  - all_future_embeddings_with_special.npz (future embeddings)

Outputs (saved to OUTPUT_DIR):
  fp_feature_importance.png/.pdf       - permutation importance bar chart
  fp_feature_comparison.png/.pdf       - positive vs negative statistical comparison
  fp_feature_analysis_summary.csv - numerical summary table
Figures generated:
  - fp_feature_importance.png/.pdf
  - fp_feature_top_group_subfeature_importance.png/.pdf
  - fp_feature_comparison.png/.pdf
"""

import os

# ================= Open-source path configuration =================
# Defaults are relative to the repository root. Set EVHOST_DATA_ROOT,
# EVHOST_OUTPUT_ROOT, or EVHOST_MODEL_ROOT to use another location.
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", "./data"),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", "./outputs"),
    "model_root": os.environ.get("EVHOST_MODEL_ROOT", "./models"),
}

import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evhost.models import FusionClassifier
from evhost import common_subset
from evhost.plotting import (
    figure_size_from_cm,
    save_figure_with_pdf,
    setup_publication_style,
    get_style_constants,
    style_axis,
)

# Workflow overview:
# 1. Load false-positive predictions, feature caches, embeddings, and checkpoint.
# 2. Run permutation and group-level feature analyses.
# 3. Save summary tables plus feature-importance and distribution figures.


import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Paths
# ============================================================
# Public EVHost classifier checkpoint
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
MODEL_PATH = os.environ.get("EVHOST_MODEL_PATH", os.path.join(CONFIG["model_root"], "evhost_best.pt"))

# Future prediction results (where FP samples come from)
FUTURE_PRED_DIR = (
    os.path.join(CONFIG["data_root"], "external/predictions")
)

# Future feature caches
FEATURE_CACHE_DIR = (
    os.path.join(CONFIG["data_root"], "external/feature_cache")
)
FUTURE_FEATURE_CACHES = [
    os.path.join(FEATURE_CACHE_DIR, "future_features_with_ids.pkl"),
    os.path.join(FEATURE_CACHE_DIR, "sars_features_with_ids.pkl"),
    os.path.join(FEATURE_CACHE_DIR, "influenza_features_with_ids.pkl"),
]

# Future embeddings
EMBEDDING_DIR = (
    os.path.join(CONFIG["data_root"], "external/virus_embedding")
)
FUTURE_EMB_PATH = os.path.join(EMBEDDING_DIR, "all_future_embeddings_with_special.npz")

EXCEL_PATH = os.environ.get(
    "EVHOST_ALL_FUTURE_EXCEL",
    os.path.join(CONFIG["data_root"], "bert_infect_dataset/all_future_data_compare.xlsx"),
)


def restrict_to_common_subset(pred_df):
    """Keep only the sequences for which every compared model produced a score.

    Permutation importance describes model behaviour on the data it is scored
    on, so the analysis uses the same common comparable subset as the model
    comparison.
    """
    try:
        excel = pd.read_excel(EXCEL_PATH, sheet_name=0)
        frame = common_subset.build_common_subset(
            our_df=pred_df, excel_df=excel, binary_df=None, id_column="ID")
        keep = common_subset.common_mask(
            frame, ["dnabert", "vibe", "deepac", "zoonotic_rank", "blast", "kNN",
                    "BioMLP_Fusion"])
        common_ids = set(frame.loc[keep, "virus_ID"].astype(str))
    except Exception as exc:
        print(f"  [WARNING] common subset unavailable ({exc}); using all predictions")
        return pred_df

    ids = pred_df["ID"].astype(str)
    common_base = {v.split(".")[0] for v in common_ids}
    keep_mask = ids.isin(common_ids) | ids.str.split(".").str[0].isin(common_base)
    out = pred_df.loc[keep_mask].reset_index(drop=True)
    print(f"  Restricted to the common comparable subset: {len(pred_df)} -> {len(out)} samples")
    return out


OUTPUT_DIR = os.path.join(
    os.path.join(CONFIG["data_root"], "compare_results/false_positive_analysis"), "fp_feature_analysis"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Feature group definitions
# ============================================================
# Dimensions must match extract_all_features_with_ids.py
# Feature and model dimensions. These values must match the generated caches and checkpoints.
CUB_DIM = 64
DINUC_DIM = 16
CPB_DIM = 256
CPB_COMPRESSED_DIM = 64
AA_FREQ_DIM = 20
BRIDGE_DINUC_DIM = 16
ADAPTATION_DIM = 24
ZOONOTIC_DIM = 7

HIDDEN_DIM = 1920
EVO_REDUCED_DIM = 512
D_BIO = 256
BIO_HIDDEN = 256
FUSION_HIDDEN = 512
BIO_TOTAL_DIM = CPB_COMPRESSED_DIM + CUB_DIM + DINUC_DIM + AA_FREQ_DIM + BRIDGE_DINUC_DIM + ADAPTATION_DIM + ZOONOTIC_DIM  # 211

ALL_CODONS = [a + b + c for a in 'ACGT' for b in 'ACGT' for c in 'ACGT']
STOP_CODONS = {'TAA', 'TAG', 'TGA'}
SENSE_CODONS = [codon for codon in ALL_CODONS if codon not in STOP_CODONS]
DINUC_NAMES = [a + b for a in 'ACGT' for b in 'ACGT']
CODON_TO_AA = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

# Feature group metadata: (key_in_cache, dim, display_name, sub_feature_names)
# Sub-feature names for interpretable groups
# Adaptation: 24d = CAI(1) + CpG_OE(1) + UpA_OE(1) + dinuc_OE(16) + GC3(1) + ENC(1) + tAI(1) + GC_content(1) + CpG_ratio(1)
# For analysis, merge the 16 dinuc_OE into one group mean
ADAPTATION_NAMES_RAW = [
    'CAI', 'CpG_OE', 'UpA_OE',
    *[f'dinuc_OE_{a}{b}' for a in 'ACGT' for b in 'ACGT'],
    'GC3', 'ENC_norm', 'tAI', 'GC_content', 'CpG_ratio',
]
# Condensed adaptation features for display
ADAPTATION_DISPLAY = [
    ('CAI',        [0]),
    ('CpG_OE',    [1]),
    ('UpA_OE',    [2]),
    ('Dinuc_OE',  list(range(3, 19))),   # 16 dinuc O/E values -> mean
    ('GC3',       [19]),
    ('ENC_norm',  [20]),
    ('tAI',       [21]),
    ('GC_content',[22]),
    ('CpG_ratio', [23]),
]
ADAPTATION_NAMES = [name for name, _ in ADAPTATION_DISPLAY]
ZOONOTIC_NAMES = [
    'seq_complexity', 'codon_flexibility', 'human_codon_dist',
    'CpG_suppression', 'UpA_suppression', 'GC_skew', 'AT_skew',
]
AA_NAMES = list('ACDEFGHIKLMNPQRSTVWY')

FEATURE_GROUPS = [
    ('cub',          CUB_DIM,          'Codon Usage Bias (CUB)',
     [f'codon_{codon}' for codon in ALL_CODONS]),
    ('dinuc',        DINUC_DIM,        'Dinucleotide Freq',
     [f'dinuc_{dinuc}' for dinuc in DINUC_NAMES]),
    ('aa_freq',      AA_FREQ_DIM,      'Amino Acid Freq',       AA_NAMES),
    ('bridge_dinuc', BRIDGE_DINUC_DIM, 'Bridge Dinucleotide',
     [f'bridge_{dinuc}' for dinuc in DINUC_NAMES]),
    ('adaptation',   ADAPTATION_DIM,   'Host Adaptation',        ADAPTATION_NAMES),
    ('zoonotic',     ZOONOTIC_DIM,     'Zoonotic Potential',      ZOONOTIC_NAMES),
]
# CPB is handled separately (compressed in model)
CPB_PAIRS = [(c1, c2) for c1 in SENSE_CODONS for c2 in SENSE_CODONS][:CPB_DIM]
CPB_NAMES = [f'cpb_{c1}>{c2}' for c1, c2 in CPB_PAIRS]


# ============================================================
# Data loading
# ============================================================
def load_predictions():
    """Load future prediction CSVs, return combined DataFrame."""
    dfs = []
    # Future predictions: all_future, sars_cov_2, influenza
    for fname in ['all_future_predictions.csv', 'sars_cov_2_predictions.csv',
                  'influenza_predictions.csv']:
        path = os.path.join(FUTURE_PRED_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['source'] = fname.replace('_predictions.csv', '')
            dfs.append(df)
            print(f'  Loaded {fname}: {len(df)} samples')
    if not dfs:
        raise FileNotFoundError(f'No prediction CSVs found in {FUTURE_PRED_DIR}')
    combined = pd.concat(dfs, ignore_index=True)

    # Deduplicate by ID (SARS/Influenza may overlap with all_future)
    combined = combined.drop_duplicates(subset='ID', keep='first').reset_index(drop=True)
    print(f'  Total unique samples: {len(combined)}')

    # Classify: TP, FP, TN, FN
    combined['category'] = 'TN'
    combined.loc[(combined['true_label'] == 1) & (combined['pred'] == 1), 'category'] = 'TP'
    combined.loc[(combined['true_label'] == 0) & (combined['pred'] == 1), 'category'] = 'FP'
    combined.loc[(combined['true_label'] == 1) & (combined['pred'] == 0), 'category'] = 'FN'

    for cat in ['TP', 'FP', 'TN', 'FN']:
        print(f'    {cat}: {(combined["category"] == cat).sum()}')
    return combined


# Load all future feature cache pickles, merge into unified ID map.
def load_feature_caches():
    """Load all future feature cache pickles, merge into unified ID map."""
    unified = {'ids': [], 'cub': [], 'dinuc': [], 'cpb': [], 'aa_freq': [],
               'bridge_dinuc': [], 'adaptation': [], 'zoonotic': []}
    for cache_path in FUTURE_FEATURE_CACHES:
        if not os.path.exists(cache_path):
            print(f'  [WARNING] Not found: {cache_path}')
            continue
        print(f'  Loading: {cache_path}')
        with open(cache_path, 'rb') as f:
            cached = pickle.load(f)
        n = len(cached.get('ids', []))
        unified['ids'].extend([str(s) for s in cached['ids']])
        for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
            if key in cached:
                unified[key].append(cached[key])
        print(f'    {n} samples')

    # Stack arrays
    for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
        if unified[key]:
            unified[key] = np.concatenate(unified[key], axis=0)
        else:
            unified[key] = np.zeros((0, 0), dtype=np.float32)

    print(f'  Total cached samples: {len(unified["ids"])}')
    return unified


# Match feature vectors to prediction IDs. Returns dict of arrays per group.
def match_features_to_predictions(pred_df, cached):
    """Match feature vectors to prediction IDs. Returns dict of arrays per group."""
    cached_ids = [str(s) for s in cached.get('ids', [])]
    id_to_idx = {}
    for i, sid in enumerate(cached_ids):
        id_to_idx[sid] = i
        if '.' in sid:
            id_to_idx[sid.split('.')[0]] = i

    pred_ids = pred_df['ID'].astype(str).tolist()
    n = len(pred_ids)

    matched_mask = np.zeros(n, dtype=bool)
    feature_arrays = {}
    for key, dim, _, _ in FEATURE_GROUPS:
        feature_arrays[key] = np.zeros((n, dim), dtype=np.float32)
    feature_arrays['cpb'] = np.zeros((n, CPB_DIM), dtype=np.float32)

    for i, pid in enumerate(pred_ids):
        idx = id_to_idx.get(pid)
        if idx is None and '.' in pid:
            idx = id_to_idx.get(pid.split('.')[0])
        if idx is not None:
            matched_mask[i] = True
            for key in feature_arrays:
                if key in cached and idx < len(cached[key]):
                    feature_arrays[key][i] = cached[key][idx]

    print(f'  Matched features: {matched_mask.sum()}/{n} ({matched_mask.sum()/n*100:.1f}%)')
    return feature_arrays, matched_mask


# ============================================================
# Analysis 1: Permutation Feature Importance
# ============================================================
def compute_permutation_importance(model, evo_emb, cpb, non_cpb, labels,
                                   device, n_repeats=10):
    """
    Shuffle each individual sub-feature and measure AUC drop.
    For CPB (256d), only test group-level (too many sub-features).
    For other groups, test each sub-feature individually.
    Returns dict: feature_name -> (mean_auc_drop, std_auc_drop).
    """
    model.eval()
    evo_t = torch.tensor(evo_emb, dtype=torch.float32).to(device)
    cpb_t = torch.tensor(cpb, dtype=torch.float32).to(device)
    non_cpb_t = torch.tensor(non_cpb, dtype=torch.float32).to(device)

    with torch.no_grad():
        base_logits = model(evo_t, cpb_t, non_cpb_t).cpu().numpy()
    base_probs = 1 / (1 + np.exp(-base_logits))
    base_auc = roc_auc_score(labels, base_probs)
    print(f'  Baseline AUC: {base_auc:.4f}')

    def _shuffle_non_cpb_cols(start, end):
        drops = []
        for _ in range(n_repeats):
            perm = non_cpb_t.clone()
            perm_idx = torch.randperm(perm.size(0))
            perm[:, start:end] = perm[perm_idx, start:end]
            with torch.no_grad():
                logits = model(evo_t, cpb_t, perm).cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            auc = roc_auc_score(labels, probs)
            drops.append(base_auc - auc)
        return np.mean(drops), np.std(drops)

    results = {}

    # CPB group-level (256d, too large for per-feature)
    drops = []
    for _ in range(n_repeats):
        perm_cpb = cpb_t[torch.randperm(cpb_t.size(0))]
        with torch.no_grad():
            logits = model(evo_t, perm_cpb, non_cpb_t).cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))
        auc = roc_auc_score(labels, probs)
        drops.append(base_auc - auc)
    results['CPB (group)'] = (np.mean(drops), np.std(drops))

    # Non-CPB: per sub-feature for adaptation/zoonotic, group-level for others
    offset = 0
    for key, dim, display_name, sub_names in FEATURE_GROUPS:
        if key == 'adaptation':
            print(f'    {display_name} (condensed sub-features)...')
            for fname, indices in ADAPTATION_DISPLAY:
                if len(indices) == 1:
                    col = offset + indices[0]
                    results[fname] = _shuffle_non_cpb_cols(col, col + 1)
                else:
                    # Shuffle the group of columns together
                    start_col = offset + indices[0]
                    end_col = offset + indices[-1] + 1
                    results[fname] = _shuffle_non_cpb_cols(start_col, end_col)
        elif key == 'zoonotic' and sub_names:
            print(f'    {display_name} ({dim} sub-features)...')
            for j, fname in enumerate(sub_names):
                col = offset + j
                results[fname] = _shuffle_non_cpb_cols(col, col + 1)
        else:
            print(f'    {display_name} (group)...')
            results[display_name] = _shuffle_non_cpb_cols(offset, offset + dim)
        offset += dim

    return results, base_auc


# Return column offsets for each non-CPB feature group in model input order.
def get_non_cpb_feature_offsets():
    """Return column offsets for each non-CPB feature group in model input order."""
    offsets = {}
    offset = 0
    for key, dim, display_name, sub_names in FEATURE_GROUPS:
        offsets[key] = {
            'start': offset,
            'end': offset + dim,
            'display_name': display_name,
            'sub_names': sub_names,
        }
        offset += dim
    return offsets


# Map an aggregate importance row to the raw columns that can be inspected.
def detailed_group_spec(parent_feature):
    """Map an aggregate importance row to the raw columns that can be inspected."""
    offsets = get_non_cpb_feature_offsets()
    canonical = canonical_feature_name(parent_feature)

    if canonical == 'CPB (group)':
        return {
            'kind': 'cpb',
            'display_name': 'Codon pair bias (CPB)',
            'names': CPB_NAMES,
            'raw_names': [f'{c1}>{c2}' for c1, c2 in CPB_PAIRS],
            'indices': list(range(CPB_DIM)),
        }

    aggregate_specs = {
        'Codon Usage Bias (CUB)': ('cub', [f'codon_{codon}' for codon in ALL_CODONS],
                                   [codon for codon in ALL_CODONS]),
        'Dinucleotide Freq': ('dinuc', [f'dinuc_{dinuc}' for dinuc in DINUC_NAMES],
                              [dinuc for dinuc in DINUC_NAMES]),
        'Amino Acid Freq': ('aa_freq', [f'aa_{aa}' for aa in AA_NAMES],
                            [aa for aa in AA_NAMES]),
        'Bridge Dinucleotide': ('bridge_dinuc', [f'bridge_{dinuc}' for dinuc in DINUC_NAMES],
                                [dinuc for dinuc in DINUC_NAMES]),
    }
    if canonical in aggregate_specs:
        key, names, raw_names = aggregate_specs[canonical]
        group = offsets[key]
        return {
            'kind': 'non_cpb',
            'display_name': format_feature_label(canonical),
            'names': names,
            'raw_names': raw_names,
            'indices': list(range(group['start'], group['end'])),
            'key': key,
            'raw_indices': list(range(0, group['end'] - group['start'])),
        }

    if canonical == 'Dinuc_OE':
        group = offsets['adaptation']
        return {
            'kind': 'non_cpb',
            'display_name': 'Dinucleotide O/E',
            'names': [f'dinuc_OE_{dinuc}' for dinuc in DINUC_NAMES],
            'raw_names': DINUC_NAMES,
            'indices': list(range(group['start'] + 3, group['start'] + 19)),
            'key': 'adaptation',
            'raw_indices': list(range(3, 19)),
        }

    return None


# Decompose the top aggregate permutation-importance groups into individual.
def compute_top_group_subfeature_importance(
    model,
    evo_emb,
    cpb,
    non_cpb,
    cpb_raw,
    non_cpb_raw,
    labels,
    importance_dict,
    base_auc,
    device,
    top_groups=3,
    n_repeats=5,
):
    """
    Decompose the top aggregate permutation-importance groups into individual
    codons/codon pairs/sub-features using the same AUC-drop permutation test.
    """
    if not importance_dict:
        return pd.DataFrame()

    model.eval()
    labels = np.asarray(labels)
    evo_t = torch.tensor(evo_emb, dtype=torch.float32).to(device)
    cpb_t = torch.tensor(cpb, dtype=torch.float32).to(device)
    non_cpb_t = torch.tensor(non_cpb, dtype=torch.float32).to(device)

    sorted_importance = sorted(importance_dict.items(), key=lambda item: item[1][0], reverse=True)
    selected = []
    for parent_feature, (parent_drop, parent_std) in sorted_importance:
        spec = detailed_group_spec(parent_feature)
        if spec is None:
            continue
        selected.append((parent_feature, parent_drop, parent_std, spec))
        if len(selected) >= top_groups:
            break

    if not selected:
        print('  No decomposable top feature groups found for sub-feature analysis.')
        return pd.DataFrame()

    pos_mask = labels == 1
    neg_mask = labels == 0

    def cohens_d(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if len(a) < 2 or len(b) < 2:
            return 0.0
        pooled_std = np.sqrt(((len(a) - 1) * a.std()**2 + (len(b) - 1) * b.std()**2) / (len(a) + len(b) - 2))
        return (a.mean() - b.mean()) / pooled_std if pooled_std > 1e-10 else 0.0

    def shuffle_cpb_col(col):
        drops = []
        for _ in range(n_repeats):
            perm = cpb_t.clone()
            perm_idx = torch.randperm(perm.size(0))
            perm[:, col] = perm[perm_idx, col]
            with torch.no_grad():
                logits = model(evo_t, perm, non_cpb_t).cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            drops.append(base_auc - roc_auc_score(labels, probs))
        return float(np.mean(drops)), float(np.std(drops))

    def shuffle_non_cpb_col(col):
        drops = []
        for _ in range(n_repeats):
            perm = non_cpb_t.clone()
            perm_idx = torch.randperm(perm.size(0))
            perm[:, col] = perm[perm_idx, col]
            with torch.no_grad():
                logits = model(evo_t, cpb_t, perm).cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            drops.append(base_auc - roc_auc_score(labels, probs))
        return float(np.mean(drops)), float(np.std(drops))

    rows = []
    for parent_rank, (parent_feature, parent_drop, parent_std, spec) in enumerate(selected, start=1):
        print(f'    Decomposing {parent_feature} into {len(spec["indices"])} sub-features...')
        for local_rank, (name, raw_name, col) in enumerate(zip(spec['names'], spec['raw_names'], spec['indices']), start=1):
            if spec['kind'] == 'cpb':
                mean_drop, std_drop = shuffle_cpb_col(col)
                raw_values = cpb_raw[:, col]
            else:
                mean_drop, std_drop = shuffle_non_cpb_col(col)
                raw_values = non_cpb_raw[:, col]

            pos_values = raw_values[pos_mask]
            neg_values = raw_values[neg_mask]
            row = {
                'parent_rank': parent_rank,
                'parent_feature': parent_feature,
                'parent_display': spec['display_name'],
                'parent_auc_drop': float(parent_drop),
                'parent_auc_drop_std': float(parent_std),
                'sub_feature': name,
                'sub_feature_label': raw_name,
                'sub_feature_index': int(col),
                'mean_auc_drop': mean_drop,
                'std_auc_drop': std_drop,
                'relative_to_parent': mean_drop / parent_drop if abs(parent_drop) > 1e-12 else np.nan,
                'positive_mean_raw': float(np.mean(pos_values)) if len(pos_values) else np.nan,
                'negative_mean_raw': float(np.mean(neg_values)) if len(neg_values) else np.nan,
                'positive_minus_negative_raw': (
                    float(np.mean(pos_values) - np.mean(neg_values))
                    if len(pos_values) and len(neg_values) else np.nan
                ),
                'cohen_d_pos_vs_neg_raw': cohens_d(pos_values, neg_values),
            }
            if spec['kind'] == 'cpb':
                c1, c2 = CPB_PAIRS[col]
                row.update({
                    'codon_1': c1,
                    'codon_2': c2,
                    'aa_1': CODON_TO_AA.get(c1, ''),
                    'aa_2': CODON_TO_AA.get(c2, ''),
                })
            elif spec.get('key') == 'cub':
                row.update({
                    'codon': raw_name,
                    'aa': CODON_TO_AA.get(raw_name, ''),
                })
            rows.append(row)

    detail_df = pd.DataFrame(rows)
    if detail_df.empty:
        return detail_df
    return (
        detail_df
        .sort_values(['parent_rank', 'mean_auc_drop'], ascending=[True, False])
        .reset_index(drop=True)
    )


# ============================================================
# Analysis 2: Positive vs Negative Statistical Comparison
# ============================================================
def compute_group_statistics(feature_arrays, true_labels, matched_mask):
    """
    For each feature group, compute mean per sample (or use individual sub-features
    for small groups), then run KS test and Cohen's d between all positives
    and all negatives.
    Returns a DataFrame with results.
    """
    records = []

    # Masks
    pos_mask = (true_labels == 1) & matched_mask
    neg_mask = (true_labels == 0) & matched_mask

    def cohens_d(a, b):
        na, nb = len(a), len(b)
        if na < 2 or nb < 2:
            return 0.0
        pooled_std = np.sqrt(((na - 1) * a.std()**2 + (nb - 1) * b.std()**2) / (na + nb - 2))
        return (a.mean() - b.mean()) / pooled_std if pooled_std > 1e-10 else 0.0

    # Per feature group: use group mean as summary
    all_groups = [('cpb', CPB_DIM, 'Codon Pair Bias (CPB)', None)] + \
                 [(k, d, dn, sn) for k, d, dn, sn in FEATURE_GROUPS]

    for key, dim, display_name, sub_names in all_groups:
        arr = feature_arrays[key]
        # Group-level mean per sample
        pos_vals = arr[pos_mask].mean(axis=1)
        neg_vals = arr[neg_mask].mean(axis=1)

        # KS test: all positives vs all negatives
        ks_pos_neg, p_pos_neg = stats.ks_2samp(pos_vals, neg_vals) if len(pos_vals) > 1 and len(neg_vals) > 1 else (0, 1)
        d_pos_neg = cohens_d(pos_vals, neg_vals)

        records.append({
            'feature_group': display_name,
            'Positive_mean': pos_vals.mean(), 'Negative_mean': neg_vals.mean(),
            'KS_PosvsNeg': ks_pos_neg, 'p_PosvsNeg': p_pos_neg,
            'CohenD_PosvsNeg': d_pos_neg,
        })

    # Sub-feature level only for adaptation and zoonotic
    for key, dim, display_name, sub_names in FEATURE_GROUPS:
        if key not in ('adaptation', 'zoonotic'):
            continue
        arr = feature_arrays[key]

        if key == 'adaptation':
            for fname, indices in ADAPTATION_DISPLAY:
                if len(indices) == 1:
                    pos_v = arr[pos_mask, indices[0]]
                    neg_v = arr[neg_mask, indices[0]]
                else:
                    pos_v = arr[pos_mask][:, indices].mean(axis=1)
                    neg_v = arr[neg_mask][:, indices].mean(axis=1)
                ks_pn, p_pn = stats.ks_2samp(pos_v, neg_v) if len(pos_v) > 1 and len(neg_v) > 1 else (0, 1)
                d_pn = cohens_d(pos_v, neg_v)
                records.append({
                    'feature_group': f'{display_name} > {fname}',
                    'Positive_mean': pos_v.mean(), 'Negative_mean': neg_v.mean(),
                    'KS_PosvsNeg': ks_pn, 'p_PosvsNeg': p_pn,
                    'CohenD_PosvsNeg': d_pn,
                })
        else:
            # Zoonotic: per sub-feature
            for j, fname in enumerate(sub_names):
                pos_v = arr[pos_mask, j]
                neg_v = arr[neg_mask, j]
                ks_pn, p_pn = stats.ks_2samp(pos_v, neg_v) if len(pos_v) > 1 and len(neg_v) > 1 else (0, 1)
                d_pn = cohens_d(pos_v, neg_v)
                records.append({
                    'feature_group': f'{display_name} > {fname}',
                    'Positive_mean': pos_v.mean(), 'Negative_mean': neg_v.mean(),
                    'KS_PosvsNeg': ks_pn, 'p_PosvsNeg': p_pn,
                    'CohenD_PosvsNeg': d_pn,
                })

    return pd.DataFrame(records)


# ============================================================
# Plotting
# ============================================================
C_TP = '#2ecc71'
C_FP = '#E69F00'
C_TN = '#0072B2'
FACECOLOR = '#ffffff'

setup_publication_style(base_font_size=6)
style_constants = get_style_constants()


# ============================================================
# Journal-style plotting overrides
# ============================================================
# Style axes function is now imported from evhost.plotting


FEATURE_DISPLAY_NAMES = {
    'CPB (group)': 'Codon pair bias (CPB)',
    'Codon Pair Bias (CPB)': 'Codon pair bias (CPB)',
    'Codon Usage Bias (CUB)': 'Codon usage bias (CUB)',
    'Dinucleotide Freq': 'Dinucleotide frequency',
    'Amino Acid Freq': 'Amino acid frequency',
    'Bridge Dinucleotide': 'Bridge dinucleotide frequency',
    'Host Adaptation': 'Host adaptation',
    'Zoonotic Potential': 'Zoonotic potential',
    'CpG_OE': 'CpG O/E',
    'UpA_OE': 'UpA O/E',
    'Dinuc_OE': 'Dinucleotide O/E',
    'ENC_norm': 'ENC',
    'GC_content': 'GC content',
    'CpG_ratio': 'CpG ratio',
    'seq_complexity': 'Sequence complexity',
    'codon_flexibility': 'Codon flexibility',
    'human_codon_dist': 'Human codon distance',
    'CpG_suppression': 'CpG suppression',
    'UpA_suppression': 'UpA suppression',
    'GC_skew': 'GC skew',
    'AT_skew': 'AT skew',
}


FEATURE_NAME_ALIASES = {
    'Codon Pair Bias (CPB)': 'CPB (group)',
}

BASIC_FEATURE_ORDER = [
    'CPB (group)',
    'Codon Usage Bias (CUB)',
    'Dinucleotide Freq',
    'Amino Acid Freq',
    'Bridge Dinucleotide',
]
FEATURE_AXIS_ORDER = BASIC_FEATURE_ORDER + ADAPTATION_NAMES + ZOONOTIC_NAMES
FEATURE_AXIS_RANK = {name: i for i, name in enumerate(FEATURE_AXIS_ORDER)}


# Normalize feature names so importance and comparison plots share one axis order.
def canonical_feature_name(feature_name):
    """Normalize feature names so importance and comparison plots share one axis order."""
    if not isinstance(feature_name, str):
        return feature_name
    if '>' in feature_name:
        feature_name = feature_name.split('>')[-1].strip()
    return FEATURE_NAME_ALIASES.get(feature_name, feature_name)


# Feature axis sort key step used by this workflow.
def feature_axis_sort_key(feature_name):
    canonical = canonical_feature_name(feature_name)
    return FEATURE_AXIS_RANK.get(canonical, len(FEATURE_AXIS_RANK))


# Return the publication-facing feature label used consistently across plots.
def format_feature_label(feature_name):
    """Return the publication-facing feature label used consistently across plots."""
    feature_name = canonical_feature_name(feature_name)
    return FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)


# Plot permutation importance step used by this workflow.
def plot_permutation_importance(importance_dict, base_auc, out_path):
    adapt_set = set(ADAPTATION_NAMES)
    zoo_set = set(ZOONOTIC_NAMES)

    names = list(importance_dict.keys())
    means = [importance_dict[n][0] for n in names]
    stds = [importance_dict[n][1] for n in names]
    order = sorted(
        range(len(names)),
        key=lambda i: (feature_axis_sort_key(names[i]), canonical_feature_name(names[i])),
    )
    names = [names[i] for i in order]
    means = [means[i] for i in order]
    stds = [stds[i] for i in order]

    def _color(n):
        if n in adapt_set:
            return C_FP
        if n in zoo_set:
            return '#CC79A7'
        return C_TN

    colors = [_color(n) for n in names]
    display_names = [format_feature_label(n) for n in names]
    height_cm = min(14.8, max(6.6, len(names) * 0.39))
    fig, ax = plt.subplots(figsize=figure_size_from_cm(9.0, height_cm), facecolor=FACECOLOR)
    y = np.arange(len(names))
    bars = ax.barh(y, means, xerr=stds, color=colors, edgecolor='none', linewidth=0.0, capsize=2, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontsize=style_constants['TICK_FONT_SIZE'])
    ax.set_xlabel('AUC drop', fontsize=style_constants['TICK_FONT_SIZE'] + 1)
    ax.set_title(f'Permutation feature importance (baseline AUC={base_auc:.4f})', fontsize=style_constants['TICK_FONT_SIZE'] + 1, fontweight='normal', color=style_constants['TEXT_COLOR'], pad=4)
    ax.axvline(0, color=style_constants['TEXT_COLOR'], linewidth=0.8, linestyle='--')
    ax.grid(axis='x', alpha=style_constants['GRID_ALPHA'], linestyle='--', linewidth=style_constants['GRID_LINEWIDTH'], color=style_constants['TEXT_COLOR'])
    ax.invert_yaxis()
    ax.legend(
        handles=[
            mpatches.Patch(color=C_TN, label='Basic features'),
            mpatches.Patch(color=C_FP, label='Host adaptation'),
            mpatches.Patch(color='#CC79A7', label='Zoonotic potential'),
        ],
        fontsize=style_constants['LEGEND_FONT_SIZE'],
        frameon=False,
        loc='lower right',
        handlelength=1.0,
        handletextpad=0.4,
    )
    max_std = max(stds) if stds else 0
    for bar, m in zip(bars, means):
        ax.text(bar.get_width() + max_std * 0.3 + 0.001, bar.get_y() + bar.get_height() / 2, f'{m:.4f}',
                va='center', fontsize=style_constants['ANNOTATION_FONT_SIZE'], color=style_constants['TEXT_COLOR'])
    style_axis(ax, facecolor=FACECOLOR)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.94, bottom=0.08)
    save_figure_with_pdf(fig, out_path, facecolor=FACECOLOR)
    plt.close(fig)


# Convert a plot label into a compact filename-safe suffix.
def safe_filename_part(text):
    """Convert a plot label into a compact filename-safe suffix."""
    text = str(text).lower()
    return '_'.join(
        part for part in ''.join(ch if ch.isalnum() else '_' for ch in text).split('_')
        if part
    )


# Plot each top aggregate group's highest-contributing sub-features separately.
def plot_top_group_subfeature_importance(detail_df, out_path, top_k=15):
    """Plot each top aggregate group's highest-contributing sub-features separately."""
    if detail_df is None or detail_df.empty:
        return

    parent_ranks = sorted(detail_df['parent_rank'].dropna().unique())
    out_root, out_ext = os.path.splitext(out_path)
    out_ext = out_ext or '.png'

    for parent_rank in parent_ranks:
        sub = (
            detail_df[detail_df['parent_rank'] == parent_rank]
            .sort_values('mean_auc_drop', ascending=False)
            .head(top_k)
            .copy()
        )
        sub = sub.sort_values('mean_auc_drop', ascending=True)
        y = np.arange(len(sub))
        parent_display = sub['parent_display'].iloc[0]
        parent_drop = sub['parent_auc_drop'].iloc[0]
        labels = sub['sub_feature_label'].astype(str).values
        means = sub['mean_auc_drop'].values
        stds = sub['std_auc_drop'].values
        colors = [C_TN if parent_rank != 1 else C_FP for _ in range(len(sub))]

        fig_height_cm = max(5.0, 2.2 + len(sub) * 0.28)
        fig, ax = plt.subplots(
            figsize=figure_size_from_cm(9.5, fig_height_cm),
            facecolor=FACECOLOR,
        )
        ax.barh(y, means, xerr=stds, color=colors, edgecolor='none', alpha=0.86, capsize=2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=style_constants['TICK_FONT_SIZE'])
        ax.set_xlabel('AUC drop', fontsize=style_constants['TICK_FONT_SIZE'] + 1)
        ax.set_title(
            f'{parent_display}: top sub-features (group AUC drop={parent_drop:.4f})',
            fontsize=style_constants['TICK_FONT_SIZE'] + 1,
            fontweight='normal',
            color=style_constants['TEXT_COLOR'],
            pad=4,
        )
        ax.axvline(0, color=style_constants['TEXT_COLOR'], linewidth=0.8, linestyle='--')
        ax.grid(axis='x', alpha=style_constants['GRID_ALPHA'], linestyle='--', linewidth=style_constants['GRID_LINEWIDTH'], color=style_constants['TEXT_COLOR'])
        max_std = max(stds) if len(stds) else 0
        for yi, value in zip(y, means):
            ax.text(
                value + max_std * 0.25 + 0.0005,
                yi,
                f'{value:.4f}',
                va='center',
                fontsize=style_constants['ANNOTATION_FONT_SIZE'],
                color=style_constants['TEXT_COLOR'],
            )
        style_axis(ax, facecolor=FACECOLOR)

        suffix = safe_filename_part(parent_display)
        split_out_path = f'{out_root}_rank{int(parent_rank)}_{suffix}{out_ext}'
        fig.subplots_adjust(left=0.22, right=0.985, top=0.91, bottom=0.12)
        save_figure_with_pdf(fig, split_out_path, facecolor=FACECOLOR)
        plt.close(fig)


# Plot feature comparison step used by this workflow.
def plot_feature_comparison(stat_df, out_path):
    adapt_set = set(ADAPTATION_NAMES)
    zoo_set = set(ZOONOTIC_NAMES)

    basic_groups = stat_df[
        ~stat_df['feature_group'].str.contains('>') &
        ~stat_df['feature_group'].isin(['Host Adaptation', 'Zoonotic Potential'])
    ].copy()
    basic_groups['short_name'] = basic_groups['feature_group'].apply(format_feature_label)
    sub = stat_df[stat_df['feature_group'].str.contains('>')].copy()
    sub['short_name'] = sub['feature_group'].apply(format_feature_label)
    combined = pd.concat([basic_groups, sub], ignore_index=True)
    combined['axis_order'] = combined['feature_group'].apply(feature_axis_sort_key)
    combined['canonical_name'] = combined['feature_group'].apply(canonical_feature_name)
    combined = combined.sort_values(['axis_order', 'canonical_name'], kind='stable').reset_index(drop=True)

    height_cm = min(15.0, max(6.6, len(combined) * 0.43))
    fig, ax = plt.subplots(figsize=figure_size_from_cm(9.8, height_cm), facecolor=FACECOLOR)
    y = np.arange(len(combined))

    def _color(feature_name):
        canonical = canonical_feature_name(feature_name)
        if canonical in adapt_set:
            return C_FP
        if canonical in zoo_set:
            return '#CC79A7'
        return C_TN

    colors = [_color(n) for n in combined['feature_group'].values]
    d_values = combined['CohenD_PosvsNeg'].values
    ax.barh(y, d_values, color=colors, alpha=0.84, edgecolor='none')
    ax.set_yticks(y)
    ax.set_yticklabels(combined['short_name'].values, fontsize=style_constants['TICK_FONT_SIZE'])
    ax.set_xlabel("Cohen's d", fontsize=style_constants['TICK_FONT_SIZE'] + 1)
    ax.set_title("Feature profile: all positives vs all negatives", fontsize=style_constants['TICK_FONT_SIZE'] + 1, fontweight='normal', color=style_constants['TEXT_COLOR'], pad=4)
    ax.axvline(0, color=style_constants['TEXT_COLOR'], linewidth=0.8, linestyle='--')
    xmin = min(-0.65, float(np.nanmin(d_values)) - 0.04)
    xmax = max(0.65, float(np.nanmax(d_values)) + 0.04)
    ax.set_xlim(xmin, xmax)
    ax.legend(
        handles=[
            mpatches.Patch(color=C_TN, label='Basic features'),
            mpatches.Patch(color=C_FP, label='Host adaptation'),
            mpatches.Patch(color='#CC79A7', label='Zoonotic potential'),
        ],
        fontsize=style_constants['LEGEND_FONT_SIZE'],
        frameon=False,
        loc='lower left',
        bbox_to_anchor=(1.02, 0.02),
        handlelength=1.0,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    ax.grid(axis='x', alpha=style_constants['GRID_ALPHA'], linestyle='--', linewidth=style_constants['GRID_LINEWIDTH'], color=style_constants['TEXT_COLOR'])
    ax.invert_yaxis()
    style_axis(ax, facecolor=FACECOLOR)
    fig.subplots_adjust(left=0.30, right=0.76, top=0.94, bottom=0.08)
    save_figure_with_pdf(fig, out_path, facecolor=FACECOLOR)
    plt.close(fig)


# Plot feature distributions step used by this workflow.


# ============================================================
# Main
# ============================================================
def main():
    print('=' * 65)
    print('FP Genomic Feature Analysis')
    print('=' * 65)

    # --- Load data ---
    print('\n[1/5] Loading predictions...')
    pred_df = restrict_to_common_subset(load_predictions())

    print('\n[2/5] Loading feature caches (future data)...')
    cached = load_feature_caches()

    print('\n[3/5] Matching features to predictions...')
    feature_arrays, matched_mask = match_features_to_predictions(pred_df, cached)
    categories = pred_df['category'].values

    # Build non-CPB concat (same order as model)
    non_cpb_parts = []
    for key, dim, _, _ in FEATURE_GROUPS:
        non_cpb_parts.append(feature_arrays[key])
    non_cpb_all = np.concatenate(non_cpb_parts, axis=-1)
    cpb_all = feature_arrays['cpb']

    # --- Analysis 1: Permutation Importance ---
    print('\n[4/5] Permutation Feature Importance...')
    importance_dict = None
    base_auc = None
    detailed_importance_df = pd.DataFrame()
    if os.path.exists(MODEL_PATH):
        print(f'  Loading model: {MODEL_PATH}')
        checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model = FusionClassifier(
            d_evo=checkpoint.get('d_evo', HIDDEN_DIM),
            k_bio=checkpoint.get('k_bio', BIO_TOTAL_DIM),
            d_bio=checkpoint.get('d_bio', D_BIO),
            fusion_hidden=checkpoint.get('fusion_hidden', FUSION_HIDDEN),
            evo_reduced_dim=checkpoint.get('evo_reduced_dim', EVO_REDUCED_DIM),
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)

        # Normalize features using saved stats
        cpb_mean = checkpoint.get('cpb_mean')
        cpb_std = checkpoint.get('cpb_std')
        non_cpb_mean = checkpoint.get('non_cpb_mean')
        non_cpb_std = checkpoint.get('non_cpb_std')

        cpb_norm = (cpb_all - cpb_mean) / (cpb_std + 1e-8) if cpb_mean is not None else cpb_all
        non_cpb_norm = (non_cpb_all - non_cpb_mean) / (non_cpb_std + 1e-8) if non_cpb_mean is not None else non_cpb_all

        # Use all matched future samples for importance analysis
        use_mask = matched_mask.copy()

        # Load future embeddings for the model
        emb_path = FUTURE_EMB_PATH
        if os.path.exists(emb_path):
            print(f'  Loading embeddings: {emb_path}')
            emb_data = np.load(emb_path)
            emb_all = emb_data['embeddings']
            emb_ids = [str(s) for s in emb_data['ids']]
            emb_id_to_idx = {}
            for i, sid in enumerate(emb_ids):
                emb_id_to_idx[sid] = i
                if '.' in sid:
                    emb_id_to_idx[sid.split('.')[0]] = i

            # Match embeddings to pred_df
            evo_emb = np.zeros((len(pred_df), HIDDEN_DIM), dtype=np.float32)
            emb_matched = np.zeros(len(pred_df), dtype=bool)
            for i, pid in enumerate(pred_df['ID'].astype(str)):
                idx = emb_id_to_idx.get(pid) or emb_id_to_idx.get(pid.split('.')[0])
                if idx is not None:
                    evo_emb[i] = emb_all[idx]
                    emb_matched[i] = True

            use_mask = use_mask & emb_matched
            print(f'  Samples for importance analysis: {use_mask.sum()}')

            importance_dict, base_auc = compute_permutation_importance(
                model,
                evo_emb[use_mask],
                cpb_norm[use_mask],
                non_cpb_norm[use_mask],
                pred_df.loc[use_mask, 'true_label'].values,
                device, n_repeats=10,
            )
            print('  Decomposing top aggregate feature groups...')
            detailed_importance_df = compute_top_group_subfeature_importance(
                model,
                evo_emb[use_mask],
                cpb_norm[use_mask],
                non_cpb_norm[use_mask],
                cpb_all[use_mask],
                non_cpb_all[use_mask],
                pred_df.loc[use_mask, 'true_label'].values,
                importance_dict,
                base_auc,
                device,
                top_groups=3,
                n_repeats=5,
            )
            del emb_all, evo_emb
        else:
            print(f'  [SKIP] Embedding file not found: {emb_path}')
            print('  Permutation importance requires embeddings. Skipping.')
    else:
        print(f'  [SKIP] Model checkpoint not found: {MODEL_PATH}')

    # --- Analysis 2: Statistical Comparison ---
    print('\n[5/5] Statistical comparison & visualization...')
    stat_df = compute_group_statistics(
        feature_arrays,
        pred_df['true_label'].values,
        matched_mask,
    )

    # Count matched samples in the two comparison groups
    n_pos = ((pred_df['true_label'].values == 1) & matched_mask).sum()
    n_neg = ((pred_df['true_label'].values == 0) & matched_mask).sum()
    print(f'  Samples for positive-vs-negative comparison: positives={n_pos}, negatives={n_neg}')

    # Count how many sub-features differ between positives and negatives
    sub_rows = stat_df[stat_df['feature_group'].str.contains('>')]
    if len(sub_rows) > 0:
        n_p_lt_005 = (sub_rows['p_PosvsNeg'] < 0.05).sum()
        print(f'  Sub-features with positive-vs-negative KS p < 0.05: {n_p_lt_005}/{len(sub_rows)} '
              f'({n_p_lt_005/len(sub_rows)*100:.1f}%)')

    # --- Save results ---
    summary_path = os.path.join(OUTPUT_DIR, 'fp_feature_analysis_summary.csv')
    stat_df.to_csv(summary_path, index=False)
    print(f'  Saved summary: {summary_path}')

    if detailed_importance_df is not None and not detailed_importance_df.empty:
        detail_path = os.path.join(OUTPUT_DIR, 'fp_feature_top_group_subfeature_importance.csv')
        detailed_importance_df.to_csv(detail_path, index=False)
        print(f'  Saved top-group sub-feature importance: {detail_path}')

    # --- Plot ---
    if importance_dict is not None:
        plot_permutation_importance(
            importance_dict, base_auc,
            os.path.join(OUTPUT_DIR, 'fp_feature_importance.png')
        )
        if detailed_importance_df is not None and not detailed_importance_df.empty:
            plot_top_group_subfeature_importance(
                detailed_importance_df,
                os.path.join(OUTPUT_DIR, 'fp_feature_top_group_subfeature_importance.png')
            )

    plot_feature_comparison(
        stat_df,
        os.path.join(OUTPUT_DIR, 'fp_feature_comparison.png')
    )


    # --- Print key findings ---
    print('\n' + '=' * 65)
    print('Key Findings')
    print('=' * 65)
    grp_rows = stat_df[~stat_df['feature_group'].str.contains('>')]
    grp_rows = grp_rows.assign(abs_d=grp_rows['CohenD_PosvsNeg'].abs()).sort_values('abs_d', ascending=False)
    print(f'\n  Feature groups with the largest positive-vs-negative differences:')
    for _, row in grp_rows.iterrows():
        print(f"    - {row['feature_group']}  (d_PosvsNeg={row['CohenD_PosvsNeg']:.3f}, "
              f"KS={row['KS_PosvsNeg']:.3f}, p={row['p_PosvsNeg']:.3g})")

    if importance_dict:
        print(f'\n  Top important feature groups (by AUC drop):')
        sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1][0], reverse=True)
        for name, (mean_drop, std_drop) in sorted_imp[:5]:
            print(f'    - {name}: AUC drop = {mean_drop:.4f} +/- {std_drop:.4f}')

    if detailed_importance_df is not None and not detailed_importance_df.empty:
        print(f'\n  Highest-contributing sub-features inside top aggregate groups:')
        for parent_rank in sorted(detailed_importance_df['parent_rank'].unique()):
            sub = detailed_importance_df[detailed_importance_df['parent_rank'] == parent_rank].head(5)
            parent = sub['parent_feature'].iloc[0]
            print(f'    {parent}:')
            for _, row in sub.iterrows():
                print(f"      - {row['sub_feature_label']}: AUC drop = {row['mean_auc_drop']:.4f} "
                      f"+/- {row['std_auc_drop']:.4f}")

    print('\n' + '=' * 65)
    print('Done.')
    print('=' * 65)


if __name__ == '__main__':
    main()


