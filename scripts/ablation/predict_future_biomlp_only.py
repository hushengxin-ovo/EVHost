# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the BioMLP-only ablation model on future datasets."""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load the BioMLP-only checkpoint and stored feature normalization.
# 2. Align future, SARS-CoV-2-related, and influenza feature caches.
# 3. Export future prediction tables for the ablation study.


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, Optional
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, roc_auc_score,
    precision_score, confusion_matrix
)

from evhost.models import BioClassifier
from evhost.utils import set_seed, normalize_bio



MODEL_DIR = os.path.join(CONFIG["output_root"], "results_biomlp_only")
MODEL_PATH = os.path.join(MODEL_DIR, "bio_classifier.pt")


# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
SARS_COV2_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
INFLUENZA_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")


NEW_FEATURE_CACHE_DIR = os.path.join(CONFIG["data_root"], "features")


OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_biomlp_only_future")


FUTURE_YEAR_START = 2018

# Training, splitting, and reproducibility settings.
RANDOM_SEED = 42


# Load future data.
def load_future_data() -> pd.DataFrame:
    """Load future data."""
    print(f"[DATA] Loading from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    df['Species'] = df['Species'].astype(str).str.strip()
    df['Host'] = df['Host'].astype(str).str.strip()
    df = df[df['Species'] != 'Unknown'].copy()


    if 'dataset' in df.columns:
        df = df[df['dataset'] == 'future'].copy()
        print(f"  Using dataset=='future' filter")
    else:

        if 'collection_year' in df.columns:
            df = df[df['collection_year'] >= FUTURE_YEAR_START].copy()
            print(f"  Using year >= {FUTURE_YEAR_START} filter")
        else:
            raise ValueError("No 'dataset' or 'collection_year' column found in metadata!")


    df['label'] = df['Host'].apply(
        lambda h: 1 if 'human' in str(h).lower() or 'homo sapiens' in str(h).lower() else 0
    )

    print(f"  Total samples: {len(df)}")
    print(f"  Positive (human): {df['label'].sum()}")
    print(f"  Unlabeled: {(df['label'] == 0).sum()}")

    return df


# Load genomic feature arrays and apply normalization when provided.
def load_bio_features(df: pd.DataFrame, bio_mean: np.ndarray, bio_std: np.ndarray):
    """Load genomic feature arrays and apply normalization when provided."""

    id_col = df.columns[0]
    ids = df[id_col].tolist()
    labels = df['label'].values


    base_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "future_features_with_ids.pkl")

    if not os.path.exists(base_cache):
        raise FileNotFoundError(f"Feature cache not found: {base_cache}")

    print(f"  Loading features from: {base_cache}")
    with open(base_cache, 'rb') as f:
        cached = pickle.load(f)


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        cached_id_to_idx[str(sid).split('.')[0]] = i



    bio_feats_list = []
    valid_indices = []
    valid_ids = []

    for i, vid in enumerate(ids):
        idx = cached_id_to_idx.get(str(vid))
        if idx is None:
            idx = cached_id_to_idx.get(str(vid).split('.')[0])

        if idx is not None:
            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])

            if feat_parts:
                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                valid_indices.append(i)
                valid_ids.append(vid)

    bio_feats = np.array(bio_feats_list)
    labels = labels[valid_indices]

    bio_feats = normalize_bio(bio_feats, bio_mean, bio_std)

    print(f"[FEATURES] Loaded bio features: {bio_feats.shape}")
    print(f"  Feature breakdown: cub(64) + dinuc(16) + cpb(256) + aa_freq(20) + bridge_dinuc(16) + adaptation(24) + zoonotic(7) = 403")
    print(f"  Matched {len(valid_ids)}/{len(ids)} samples")

    return bio_feats, labels, valid_ids


# Load SARS-CoV-2-related evaluation data.
def load_sars_data(bio_mean: np.ndarray, bio_std: np.ndarray) -> Optional[Dict]:
    """Load SARS-CoV-2-related evaluation data."""
    if not os.path.exists(SARS_COV2_META_PATH):
        print("  [WARNING] SARS-CoV-2 metadata not found")
        return None

    sars_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "sars_features_with_ids.pkl")
    if not os.path.exists(sars_cache):
        print(f"  [WARNING] SARS-CoV-2 feature cache not found: {sars_cache}")
        return None


    df_sars = pd.read_csv(SARS_COV2_META_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)


    if 'Accession' in df_sars.columns:
        df_sars = df_sars.rename(columns={'Accession': 'ID'})


    if 'host_label' in df_sars.columns:
        label_col = 'host_label'
    elif 'true_label' in df_sars.columns:
        label_col = 'true_label'
    elif 'label' in df_sars.columns:
        label_col = 'label'
    else:

        df_sars['label'] = 1
        label_col = 'label'


    print(f"  Loading SARS-CoV-2 features from: {sars_cache}")
    with open(sars_cache, 'rb') as f:
        cached = pickle.load(f)


    id_col = 'ID' if 'ID' in df_sars.columns else df_sars.columns[0]
    meta_ids = df_sars[id_col].tolist()


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        if '.' in str(sid):
            cached_id_to_idx[str(sid).split('.')[0]] = i


    bio_feats_list = []
    valid_ids = []
    valid_labels = []

    for vid in meta_ids:
        idx = cached_id_to_idx.get(str(vid))
        if idx is None and '.' in str(vid):
            idx = cached_id_to_idx.get(str(vid).split('.')[0])

        if idx is not None:
            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])
                else:
                    print(f"  [WARNING] Missing feature key: {key}")
                    break
            else:

                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                valid_ids.append(vid)
                valid_labels.append(df_sars.loc[df_sars[id_col] == vid, label_col].values[0] if len(df_sars.loc[df_sars[id_col] == vid, label_col].values) > 0 else 1)

    if len(bio_feats_list) == 0:
        print(f"  [WARNING] No SARS-CoV-2 features matched")
        return None

    bio_feats = np.array(bio_feats_list)
    labels = np.array(valid_labels)


    bio_feats = normalize_bio(bio_feats, bio_mean, bio_std)

    print(f"  SARS-CoV-2: {len(labels)} samples (Human: {int(labels.sum())}, matched {len(valid_ids)}/{len(meta_ids)})")
    return {
        'bio_feats': torch.tensor(bio_feats).float(),
        'labels': labels,
        'ids': valid_ids
    }


# Load influenza evaluation data.
def load_influenza_data(bio_mean: np.ndarray, bio_std: np.ndarray) -> Optional[Dict]:
    """Load influenza evaluation data."""
    if not os.path.exists(INFLUENZA_META_PATH):
        print("  [WARNING] Influenza metadata not found")
        return None

    flu_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "influenza_features_with_ids.pkl")
    if not os.path.exists(flu_cache):
        print(f"  [WARNING] Influenza feature cache not found: {flu_cache}")
        return None


    df_flu = pd.read_csv(INFLUENZA_META_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)


    if 'Accession' in df_flu.columns:
        df_flu = df_flu.rename(columns={'Accession': 'ID'})


    if 'host_label' in df_flu.columns:
        label_col = 'host_label'
    elif 'true_label' in df_flu.columns:
        label_col = 'true_label'
    elif 'label' in df_flu.columns:
        label_col = 'label'
    else:

        df_flu['label'] = 1
        label_col = 'label'


    print(f"  Loading Influenza features from: {flu_cache}")
    with open(flu_cache, 'rb') as f:
        cached = pickle.load(f)


    id_col = 'ID' if 'ID' in df_flu.columns else df_flu.columns[0]
    meta_ids = df_flu[id_col].tolist()


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        if '.' in str(sid):
            cached_id_to_idx[str(sid).split('.')[0]] = i


    bio_feats_list = []
    valid_ids = []
    valid_labels = []

    for vid in meta_ids:
        idx = cached_id_to_idx.get(str(vid))
        if idx is None and '.' in str(vid):
            idx = cached_id_to_idx.get(str(vid).split('.')[0])

        if idx is not None:
            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])
                else:
                    print(f"  [WARNING] Missing feature key: {key}")
                    break
            else:

                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                valid_ids.append(vid)
                valid_labels.append(df_flu.loc[df_flu[id_col] == vid, label_col].values[0] if len(df_flu.loc[df_flu[id_col] == vid, label_col].values) > 0 else 1)

    if len(bio_feats_list) == 0:
        print(f"  [WARNING] No Influenza features matched")
        return None

    bio_feats = np.array(bio_feats_list)
    labels = np.array(valid_labels)


    bio_feats = normalize_bio(bio_feats, bio_mean, bio_std)

    print(f"  Influenza: {len(labels)} samples (Human: {int(labels.sum())}, matched {len(valid_ids)}/{len(meta_ids)})")
    return {
        'bio_feats': torch.tensor(bio_feats).float(),
        'labels': labels,
        'ids': valid_ids
    }




# Evaluate predictions or a model on the provided dataset.
@torch.no_grad()
def evaluate(model, bio_feats: torch.Tensor, device):
    """Evaluate predictions or a model on the provided dataset."""
    model.eval()
    bio_feats = bio_feats.to(device)


    batch_size = 128
    all_probs = []

    for i in range(0, len(bio_feats), batch_size):
        batch = bio_feats[i:i+batch_size]
        logits = model(batch)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)

    return np.array(all_probs)


# Compute classification metrics for a prediction set.
def compute_metrics(y_true, y_pred, y_probs, threshold=0.5, dataset_name=""):
    """Compute classification metrics for a prediction set."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }

    if len(np.unique(y_true)) > 1:
        metrics['auc'] = roc_auc_score(y_true, y_probs)
    else:
        metrics['auc'] = 0.5

    print(f"\n[{dataset_name}]")
    print(f"  Threshold: {threshold:.3f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1: {metrics['f1']:.4f}")
    print(f"  AUC: {metrics['auc']:.4f}")


    y_true_arr = np.array(y_true)
    y_probs_arr = np.array(y_probs)
    pos_prob = y_probs_arr[y_true_arr == 1].mean() if (y_true_arr == 1).sum() > 0 else 0
    neg_prob = y_probs_arr[y_true_arr == 0].mean() if (y_true_arr == 0).sum() > 0 else 0
    gap = pos_prob - neg_prob
    metrics['pos_mean_prob'] = pos_prob
    metrics['neg_mean_prob'] = neg_prob
    metrics['gap'] = gap
    print(f"  Pos mean prob: {pos_prob:.4f}")
    print(f"  Neg mean prob: {neg_prob:.4f}")
    print(f"  Gap (pos-neg): {gap:.4f}")

    print("  Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    return metrics




# Run the workflow for this script.
def main():
    """Run the workflow for this script."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    set_seed(RANDOM_SEED)


    print("\n" + "="*60)
    print("Step 1: Loading model")
    print("="*60)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    k_bio = checkpoint['k_bio']
    classifier_hidden = checkpoint['classifier_hidden']
    optimal_threshold = checkpoint['optimal_threshold']
    bio_mean = checkpoint['bio_mean']
    bio_std = checkpoint['bio_std']

    print(f"  Model config: k_bio={k_bio}, classifier_hidden={classifier_hidden}")
    print(f"  Optimal threshold: {optimal_threshold:.4f}")

    model = BioClassifier(
        k_bio=k_bio,
        classifier_hidden=classifier_hidden,
        dropout=0.3
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("  Model loaded successfully")


    print("\n" + "="*60)
    print("Step 2: Loading future data")
    print("="*60)

    df_future = load_future_data()
    bio_feats, labels, ids = load_bio_features(df_future, bio_mean, bio_std)

    bio_feats_t = torch.tensor(bio_feats).float()


    print("\n" + "="*60)
    print("Step 3: Loading external validation data")
    print("="*60)

    sars_data = load_sars_data(bio_mean, bio_std)
    flu_data = load_influenza_data(bio_mean, bio_std)


    print("\n" + "="*60)
    print("Step 4: Prediction")
    print("="*60)


    print("\n[Future Data - Threshold 0.5]")
    future_probs = evaluate(model, bio_feats_t, device)
    future_pred_05 = (future_probs >= 0.5).astype(int)
    future_metrics_05 = compute_metrics(labels, future_pred_05, future_probs, threshold=0.5, dataset_name="Future Data (0.5)")

    print("\n[Future Data - Optimal Threshold]")
    future_pred_opt = (future_probs >= optimal_threshold).astype(int)
    future_metrics_opt = compute_metrics(labels, future_pred_opt, future_probs, threshold=optimal_threshold, dataset_name="Future Data (Optimal)")


    sars_metrics_05 = None
    sars_metrics_opt = None
    sars_probs = None
    sars_pred_05 = None
    sars_pred_opt = None
    if sars_data is not None:
        sars_probs = evaluate(model, sars_data['bio_feats'], device)

        print("\n[SARS-CoV-2 - Threshold 0.5]")
        sars_pred_05 = (sars_probs >= 0.5).astype(int)
        sars_metrics_05 = compute_metrics(
            sars_data['labels'], sars_pred_05, sars_probs,
            threshold=0.5, dataset_name="SARS-CoV-2 (0.5)"
        )

        print("\n[SARS-CoV-2 - Optimal Threshold]")
        sars_pred_opt = (sars_probs >= optimal_threshold).astype(int)
        sars_metrics_opt = compute_metrics(
            sars_data['labels'], sars_pred_opt, sars_probs,
            threshold=optimal_threshold, dataset_name="SARS-CoV-2 (Optimal)"
        )


    flu_metrics_05 = None
    flu_metrics_opt = None
    flu_probs = None
    flu_pred_05 = None
    flu_pred_opt = None
    if flu_data is not None:
        flu_probs = evaluate(model, flu_data['bio_feats'], device)

        print("\n[Influenza - Threshold 0.5]")
        flu_pred_05 = (flu_probs >= 0.5).astype(int)
        flu_metrics_05 = compute_metrics(
            flu_data['labels'], flu_pred_05, flu_probs,
            threshold=0.5, dataset_name="Influenza (0.5)"
        )

        print("\n[Influenza - Optimal Threshold]")
        flu_pred_opt = (flu_probs >= optimal_threshold).astype(int)
        flu_metrics_opt = compute_metrics(
            flu_data['labels'], flu_pred_opt, flu_probs,
            threshold=optimal_threshold, dataset_name="Influenza (Optimal)"
        )


    print("\n" + "="*60)
    print("Step 5: Saving results")
    print("="*60)


    results_rows = [
        {
            'Dataset': 'Future', 'Threshold': 0.5,
            'AUC': future_metrics_05['auc'], 'F1': future_metrics_05['f1'],
            'Precision': future_metrics_05['precision'], 'Recall': future_metrics_05['recall'],
            'Accuracy': future_metrics_05['accuracy']
        },
        {
            'Dataset': 'Future', 'Threshold': optimal_threshold,
            'AUC': future_metrics_opt['auc'], 'F1': future_metrics_opt['f1'],
            'Precision': future_metrics_opt['precision'], 'Recall': future_metrics_opt['recall'],
            'Accuracy': future_metrics_opt['accuracy']
        }
    ]
    if sars_metrics_05 is not None:
        results_rows.append({
            'Dataset': 'SARS-CoV-2', 'Threshold': 0.5,
            'AUC': sars_metrics_05['auc'], 'F1': sars_metrics_05['f1'],
            'Precision': sars_metrics_05['precision'], 'Recall': sars_metrics_05['recall'],
            'Accuracy': sars_metrics_05['accuracy']
        })
    if sars_metrics_opt is not None:
        results_rows.append({
            'Dataset': 'SARS-CoV-2', 'Threshold': optimal_threshold,
            'AUC': sars_metrics_opt['auc'], 'F1': sars_metrics_opt['f1'],
            'Precision': sars_metrics_opt['precision'], 'Recall': sars_metrics_opt['recall'],
            'Accuracy': sars_metrics_opt['accuracy']
        })
    if flu_metrics_05 is not None:
        results_rows.append({
            'Dataset': 'Influenza', 'Threshold': 0.5,
            'AUC': flu_metrics_05['auc'], 'F1': flu_metrics_05['f1'],
            'Precision': flu_metrics_05['precision'], 'Recall': flu_metrics_05['recall'],
            'Accuracy': flu_metrics_05['accuracy']
        })
    if flu_metrics_opt is not None:
        results_rows.append({
            'Dataset': 'Influenza', 'Threshold': optimal_threshold,
            'AUC': flu_metrics_opt['auc'], 'F1': flu_metrics_opt['f1'],
            'Precision': flu_metrics_opt['precision'], 'Recall': flu_metrics_opt['recall'],
            'Accuracy': flu_metrics_opt['accuracy']
        })

    pd.DataFrame(results_rows).to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)


    pd.DataFrame({
        'ID': ids,
        'true_label': labels,
        'pred_05': future_pred_05,
        'pred_opt': future_pred_opt,
        'prob_human': future_probs
    }).to_csv(os.path.join(OUTPUT_DIR, "future_predictions.csv"), index=False)

    if sars_data is not None and sars_pred_opt is not None:
        pd.DataFrame({
            'ID': sars_data['ids'],
            'true_label': sars_data['labels'],
            'pred_05': sars_pred_05,
            'pred_opt': sars_pred_opt,
            'prob_human': sars_probs
        }).to_csv(os.path.join(OUTPUT_DIR, "sars_predictions.csv"), index=False)

    if flu_data is not None and flu_pred_opt is not None:
        pd.DataFrame({
            'ID': flu_data['ids'],
            'true_label': flu_data['labels'],
            'pred_05': flu_pred_05,
            'pred_opt': flu_pred_opt,
            'prob_human': flu_probs
        }).to_csv(os.path.join(OUTPUT_DIR, "flu_predictions.csv"), index=False)

    print(f"\n[SAVE] Results saved to: {OUTPUT_DIR}")
    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()

