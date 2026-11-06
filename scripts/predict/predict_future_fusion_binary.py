#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Evaluate the trained binary EVHost fusion model on future datasets.
Figures generated:
  - <dataset>_score_distribution.png
"""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evhost.utils import get_config, load_bio_features_by_ids, normalize_bio, evaluate, plot_score_distribution, print_host_table, predict_with_model
from evhost.models import FusionClassifier

# ================= Open-source path configuration =================
CONFIG = get_config()

# Workflow overview:
# 1. Load the trained binary fusion checkpoint and normalization statistics.
# 2. Align corrected future metadata, embeddings, and genomic features by sequence ID.
# 3. Write prediction tables and score-distribution plots.

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# ================= Configuration =================
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
BINARY_MODEL_DIR = os.path.join(CONFIG["output_root"], "results_binary_meanpool_fusion_biomlp_corrected")
PUBLIC_MODEL_PATH = os.path.join(BINARY_MODEL_DIR, "evhost_best.pt")
LEGACY_MODEL_PATH = os.path.join(BINARY_MODEL_DIR, "fusion_classifier_val_best.pt")
VAL_BEST_PATH = PUBLIC_MODEL_PATH if os.path.exists(PUBLIC_MODEL_PATH) else LEGACY_MODEL_PATH

# Corrected metadata path
DATA_PATH = os.path.join(CONFIG["data_root"], "corrected_dataset_vhdb/corrected_future.tsv")
SARS_COV2_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
INFLUENZA_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")

# Mean-pooled embedding paths
EMBEDDING_DIR = os.path.join(CONFIG["data_root"], "embeddings")
FUTURE_EMB_PATH = os.path.join(EMBEDDING_DIR, "all_future_embeddings_with_special.npz")
SARS_EMB_PATH = os.path.join(EMBEDDING_DIR, "sarbecovirus_future/future_embeddings.npz")
INFLUENZA_EMB_PATH = os.path.join(EMBEDDING_DIR, "influenza_virus_future/future_embeddings.npz")

# Feature cache
NEW_FEATURE_CACHE_DIR = os.path.join(CONFIG["data_root"], "features")

# Output
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_future_binary_meanpool_fusion_biomlp_corrected")

# Model architecture (must match training)
# Feature and model dimensions. These values must match the generated caches and checkpoints.
HIDDEN_DIM = 1920
EVO_REDUCED_DIM = 512
D_BIO = 256
BIO_HIDDEN = 256

# Bio feature dimensions
CPB_DIM = 256
CPB_COMPRESSED_DIM = 64
CUB_DIM = 64
DINUC_DIM = 16
AA_FREQ_DIM = 20
BRIDGE_DINUC_DIM = 16
ADAPTATION_DIM = 24
ZOONOTIC_DIM = 7
NON_CPB_DIM = CUB_DIM + DINUC_DIM + AA_FREQ_DIM + BRIDGE_DINUC_DIM + ADAPTATION_DIM + ZOONOTIC_DIM  # 147

# Dropout (must match training)
EVO_DROPOUT = 0.4
HEAD_DROPOUT = 0.45
BIO_DROPOUT = 0.3

# Training, splitting, and reproducibility settings.
BATCH_SIZE = 64
# Evaluation thresholds and model display mappings used in comparison figures.
DEFAULT_THRESHOLD = 0.5
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["Non-Human", "Human"]


# ================= Data Loading =================

# Load future dataset.
def load_future_dataset(emb_path, meta_path, feature_cache_path,
                         cpb_mean, cpb_std, non_cpb_mean, non_cpb_std, dataset_name="Future"):
    """Load future dataset."""
    print(f"\n  Loading {dataset_name}...")

    if not os.path.exists(emb_path):
        print(f"  [WARNING] Embedding file not found: {emb_path}")
        return None
    if not os.path.exists(meta_path):
        print(f"  [WARNING] Corrected metadata not found: {meta_path}")
        return None

    data = np.load(emb_path)
    embeddings = data['embeddings']
    ids = [str(s) for s in data['ids']]
    print(f"  Loaded {len(ids)} embeddings from {emb_path}")

    meta = pd.read_csv(meta_path, sep='\t', low_memory=False)
    id_col = 'ID' if 'ID' in meta.columns else ('Accession' if 'Accession' in meta.columns else meta.columns[0])
    label_col = 'label' if 'label' in meta.columns else ('label_corrected' if 'label_corrected' in meta.columns else None)
    host_col = 'Host' if 'Host' in meta.columns else None
    if label_col is None:
        raise ValueError(f"No label column found in corrected metadata: {meta_path}")

    id_to_label, id_to_host = {}, {}
    for _, row in meta.iterrows():
        sid = str(row[id_col]).strip()
        if not sid or sid == 'nan':
            continue
        lbl = row[label_col]
        if pd.notna(lbl):
            id_to_label[sid] = int(lbl)
            id_to_label[sid.split('.')[0]] = int(lbl)
        if host_col and host_col in meta.columns:
            host = str(row[host_col]).lower() if pd.notna(row[host_col]) else 'unknown'
            id_to_host[sid] = host
            id_to_host[sid.split('.')[0]] = host

    matched_ids, matched_indices, labels, hosts = [], [], [], []
    for i, sid in enumerate(ids):
        lbl = id_to_label.get(sid)
        if lbl is None:
            lbl = id_to_label.get(sid.split('.')[0])
        if lbl is None:
            continue
        host = id_to_host.get(sid, id_to_host.get(sid.split('.')[0], 'unknown'))
        matched_indices.append(i)
        matched_ids.append(sid)
        labels.append(int(lbl))
        hosts.append(host if host and host != 'nan' else 'unknown')
    if not matched_indices:
        print(f"  [WARNING] No IDs from {emb_path} matched corrected metadata")
        return None
    embeddings = embeddings[matched_indices]
    labels = np.array(labels)
    ids = matched_ids

    print(f"  {dataset_name}: matched {len(labels)}/{len(data['ids'])} samples (Human: {int(labels.sum())})")

    # Bio features
    features = load_bio_features_by_ids(ids, feature_cache_path, dataset_name,
                                        CPB_DIM, CUB_DIM, DINUC_DIM, AA_FREQ_DIM,
                                        BRIDGE_DINUC_DIM, ADAPTATION_DIM, ZOONOTIC_DIM)
    cpb = normalize_bio(features['cpb'], cpb_mean, cpb_std)
    non_cpb = np.concatenate([features['cub'], features['dinuc'], features['aa_freq'],
                               features['bridge_dinuc'], features['adaptation'], features['zoonotic']], axis=-1)
    non_cpb = normalize_bio(non_cpb, non_cpb_mean, non_cpb_std)

    return {
        'embeddings': embeddings, 'cpb_feats': cpb, 'non_cpb_feats': non_cpb,
        'labels': labels, 'ids': ids, 'hosts': hosts,
    }


# Load an evaluation dataset from original metadata sources without correction.
def load_dataset_from_meta_sources(emb_path, meta_sources, feature_cache_path,
                                   cpb_mean, cpb_std, non_cpb_mean, non_cpb_std,
                                   dataset_name="Dataset"):
    """Load an evaluation dataset from original metadata sources without correction."""
    print(f"\n  Loading {dataset_name}...")

    if not os.path.exists(emb_path):
        print(f"  [WARNING] Embedding file not found: {emb_path}")
        return None

    data = np.load(emb_path)
    embeddings = data['embeddings']
    ids = [str(s) for s in data['ids']]
    print(f"  Loaded {len(ids)} embeddings from {emb_path}")

    id_to_label, id_to_host = {}, {}
    for meta_path, label_col, host_col, id_col in meta_sources:
        if not os.path.exists(meta_path):
            continue
        meta = pd.read_csv(meta_path, sep='\t', skiprows=4, encoding='latin-1')
        if id_col and id_col in meta.columns:
            meta = meta.rename(columns={id_col: 'ID'})
        elif 'Accession' in meta.columns:
            meta = meta.rename(columns={'Accession': 'ID'})

        for _, row in meta.iterrows():
            sid = str(row['ID']).strip()
            if not sid or sid == 'nan':
                continue

            if label_col and label_col in meta.columns:
                lbl = row[label_col]
                if pd.notna(lbl):
                    id_to_label[sid] = int(lbl)
                    id_to_label[sid.split('.')[0]] = int(lbl)
            elif host_col and host_col in meta.columns:
                host = str(row[host_col]).lower() if pd.notna(row[host_col]) else ''
                is_human = 'human' in host or 'homo sapiens' in host
                id_to_label[sid] = 1 if is_human else 0
                id_to_label[sid.split('.')[0]] = 1 if is_human else 0

            if host_col and host_col in meta.columns:
                host = str(row[host_col]).lower() if pd.notna(row[host_col]) else 'unknown'
                id_to_host[sid] = host
                id_to_host[sid.split('.')[0]] = host

    matched_ids, matched_indices, labels, hosts = [], [], [], []
    for i, sid in enumerate(ids):
        lbl = id_to_label.get(sid)
        if lbl is None:
            lbl = id_to_label.get(sid.split('.')[0])
        if lbl is None:
            continue
        host = id_to_host.get(sid, id_to_host.get(sid.split('.')[0], 'unknown'))
        matched_indices.append(i)
        matched_ids.append(sid)
        labels.append(int(lbl))
        hosts.append(host if host and host != 'nan' else 'unknown')

    if not matched_indices:
        print(f"  [WARNING] No IDs from {emb_path} matched metadata sources")
        return None

    embeddings = embeddings[matched_indices]
    labels = np.array(labels)
    ids = matched_ids

    print(f"  {dataset_name}: matched {len(labels)}/{len(data['ids'])} samples (Human: {int(labels.sum())})")

    features = load_bio_features_by_ids(ids, feature_cache_path, dataset_name,
                                        CPB_DIM, CUB_DIM, DINUC_DIM, AA_FREQ_DIM,
                                        BRIDGE_DINUC_DIM, ADAPTATION_DIM, ZOONOTIC_DIM)
    cpb = normalize_bio(features['cpb'], cpb_mean, cpb_std)
    non_cpb = np.concatenate([
        features['cub'], features['dinuc'], features['aa_freq'],
        features['bridge_dinuc'], features['adaptation'], features['zoonotic']
    ], axis=-1)
    non_cpb = normalize_bio(non_cpb, non_cpb_mean, non_cpb_std)

    return {
        'embeddings': embeddings, 'cpb_feats': cpb, 'non_cpb_feats': non_cpb,
        'labels': labels, 'ids': ids, 'hosts': hosts,
    }


# Evaluate and save step used by this workflow.
def evaluate_and_save(model, data, device, dataset_name, output_dir, threshold=DEFAULT_THRESHOLD):
    probs = predict_with_model(model, data['embeddings'], data['cpb_feats'], data['non_cpb_feats'], device, BATCH_SIZE)
    probs = np.nan_to_num(probs, nan=0.5)
    evaluate(data['labels'], probs, threshold, dataset_name, CLASS_NAMES)
    safe_name = dataset_name.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')
    plot_score_distribution(data['labels'], probs, f"{dataset_name} (MeanPool Fusion)",
                            os.path.join(output_dir, f"{safe_name}_score_distribution.png"), threshold)
    print_host_table(data['ids'], data['labels'], probs, data['hosts'], threshold)
    df = pd.DataFrame({'ID': data['ids'], 'true_label': data['labels'],
                        'pred': (probs >= threshold).astype(int), 'prob_human': probs, 'Host': data['hosts']})
    df.to_csv(os.path.join(output_dir, f"{safe_name}_predictions.csv"), index=False)
    return probs


# ================= Main =================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device(DEVICE)

    print("=" * 70)
    print("Evaluate MeanPool Fusion Binary Model on Future Data (2018+)")
    print("=" * 70)

    # 1. Load model
    print("\n[1] Loading model...")
    if not os.path.exists(VAL_BEST_PATH):
        print(
            f"[ERROR] Model not found. Current checkpoint path: {VAL_BEST_PATH}; "
            f"checked public path {PUBLIC_MODEL_PATH} and legacy fallback {LEGACY_MODEL_PATH}"
        )
        return

    print(f"  Using checkpoint: {VAL_BEST_PATH}")
    checkpoint = torch.load(VAL_BEST_PATH, map_location=device, weights_only=False)
    d_evo = checkpoint.get('d_evo', HIDDEN_DIM)
    k_bio = checkpoint.get('k_bio', CPB_COMPRESSED_DIM + NON_CPB_DIM)
    d_bio = checkpoint.get('d_bio', D_BIO)
    evo_reduced_dim = checkpoint.get('evo_reduced_dim', EVO_REDUCED_DIM)

    model = FusionClassifier(
        d_evo=d_evo, k_bio=k_bio, d_bio=d_bio, evo_reduced_dim=evo_reduced_dim,
        evo_dropout=EVO_DROPOUT, head_dropout=HEAD_DROPOUT, bio_dropout=BIO_DROPOUT,
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  Loaded: d_evo={d_evo}, k_bio={k_bio}, d_bio={d_bio}")

    cpb_mean = checkpoint.get('cpb_mean', np.zeros(CPB_DIM))
    cpb_std = checkpoint.get('cpb_std', np.ones(CPB_DIM))
    non_cpb_mean = checkpoint.get('non_cpb_mean', np.zeros(NON_CPB_DIM))
    non_cpb_std = checkpoint.get('non_cpb_std', np.ones(NON_CPB_DIM))

    # 2. Load future data (all in one npz)
    print("\n[2] Loading future data...")

    # Meta sources: (path, label_col, host_col, id_col_rename)
    # All Future uses corrected labels, while SARS/Influenza keep their original labels.


    # contains general future + SARS + Influenza embeddings
    future_feature_path = [
        os.path.join(NEW_FEATURE_CACHE_DIR, "future_features_with_ids.pkl"),
        os.path.join(NEW_FEATURE_CACHE_DIR, "sars_features_with_ids.pkl"),
        os.path.join(NEW_FEATURE_CACHE_DIR, "influenza_features_with_ids.pkl"),
    ]
    future_data = load_future_dataset(
        FUTURE_EMB_PATH, DATA_PATH, future_feature_path,
        cpb_mean, cpb_std, non_cpb_mean, non_cpb_std, "All Future")

    # SARS-CoV-2 specific
    sars_feature_path = os.path.join(NEW_FEATURE_CACHE_DIR, "sars_features_with_ids.pkl")
    sars_meta_sources = [(SARS_COV2_META_PATH, 'host_label', 'Host', 'Accession')]
    sars_data = load_dataset_from_meta_sources(
        SARS_EMB_PATH, sars_meta_sources, sars_feature_path,
        cpb_mean, cpb_std, non_cpb_mean, non_cpb_std, "SARS-CoV-2")

    # Influenza specific
    flu_feature_path = os.path.join(NEW_FEATURE_CACHE_DIR, "influenza_features_with_ids.pkl")
    flu_meta_sources = [(INFLUENZA_META_PATH, 'label', 'host', 'Accession')]
    flu_data = load_dataset_from_meta_sources(
        INFLUENZA_EMB_PATH, flu_meta_sources, flu_feature_path,
        cpb_mean, cpb_std, non_cpb_mean, non_cpb_std, "Influenza")

    # 3. Evaluate
    print("\n[3] Evaluating...")
    threshold = DEFAULT_THRESHOLD

    if future_data is not None:
        evaluate_and_save(model, future_data, device, "All Future", OUTPUT_DIR, threshold)

    if sars_data is not None:
        evaluate_and_save(model, sars_data, device, "SARS-CoV-2", OUTPUT_DIR, threshold)

    if flu_data is not None:
        evaluate_and_save(model, flu_data, device, "Influenza", OUTPUT_DIR, threshold)

    # 4. Summary
    print("\n[4] Summary")
    print("=" * 70)
    print(f"  Model: {VAL_BEST_PATH}")
    print(f"  Threshold: {threshold}")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

