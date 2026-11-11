# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a BioMLP-only ablation model using genomic features."""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load genomic feature caches without Evo2 embeddings.
# 2. Train a BioMLP-only baseline with nnPU loss.
# 3. Save metrics and predictions for comparison with the fusion model.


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
import gc
from pathlib import Path
from typing import Tuple, Dict, Optional
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, roc_curve
)

from evhost.models import BioClassifier, nnpu_probability_loss
from evhost.utils import set_seed, compute_bio_norm_params, normalize_bio



# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
FASTA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset")
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_biomlp_only")


NEW_FEATURE_CACHE_DIR = os.path.join(CONFIG["data_root"], "features")


# Training, splitting, and reproducibility settings.
# Paper terminology: the model-selection window (2015-2017) is the union of the
# `val` mask (2015-2016, validation loss and checkpoint selection) and the
# `test` mask (2017 records, monitored only). The paper's post-2018 prediction
# benchmark is evaluated by the separate prediction scripts.
TRAIN_YEAR_END = 2014
VAL_YEAR_START = 2015
VAL_YEAR_END = 2016


BIO_INPUT_DIM = None
CLASSIFIER_HIDDEN = 128
DROPOUT = 0.3


BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 40
RANDOM_SEED = 42


PRIOR = 0.62
BETA = 0.1


STABLE_TAIL = 15






# Dataset for genomic feature tensors and labels.
class BioDataset(torch.utils.data.Dataset):
    """Dataset for genomic feature tensors and labels."""
    def __init__(self, bio_feats: torch.Tensor, labels: torch.Tensor):
        self.bio_feats = bio_feats
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.bio_feats[idx], self.labels[idx]




# Load metadata and derive binary host labels.
def load_data_and_labels() -> pd.DataFrame:
    """Load metadata and derive binary host labels."""
    print(f"[DATA] Loading from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    df['Species'] = df['Species'].astype(str).str.strip()
    df['Host'] = df['Host'].astype(str).str.strip()
    df = df[df['Species'] != 'Unknown'].copy()


    if 'dataset' in df.columns:
        df = df[df['dataset'] == 'past'].copy()


    df['label'] = df['Host'].apply(
        lambda h: 1 if 'human' in str(h).lower() or 'homo sapiens' in str(h).lower() else 0
    )

    print(f"  Total samples: {len(df)}")
    print(f"  Positive (human): {df['label'].sum()}")
    print(f"  Unlabeled: {(df['label'] == 0).sum()}")

    return df


# Load genomic feature arrays and apply normalization when provided.
def load_bio_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, list]:
    """Load genomic feature arrays and apply normalization when provided."""
    import pickle


    id_col = df.columns[0]
    ids = df[id_col].tolist()
    id_to_label = dict(zip(df[id_col].astype(str), df['label']))


    base_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "past_features_with_ids.pkl")

    if not os.path.exists(base_cache):
        raise FileNotFoundError(f"Feature cache not found: {base_cache}")

    print(f"  Loading features from: {base_cache}")
    with open(base_cache, 'rb') as f:
        cached = pickle.load(f)


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        if '.' in str(sid):
            cached_id_to_idx[str(sid).split('.')[0]] = i



    bio_feats_list = []
    labels = []
    valid_ids = []
    label_exact_matches = 0
    label_fallback_matches = 0
    label_missing = 0
    exact_zero_without_fallback = 0

    for vid in ids:
        vid_str = str(vid)
        base_id = vid_str.split('.')[0]
        exact_label = id_to_label.get(vid_str)
        fallback_label = id_to_label.get(base_id)
        label = exact_label or fallback_label

        if exact_label is not None and exact_label != 0:
            label_exact_matches += 1
        elif exact_label == 0 and fallback_label is not None:
            label_fallback_matches += 1
        elif exact_label == 0 and fallback_label is None:
            exact_zero_without_fallback += 1
            label_missing += 1
        elif fallback_label is not None:
            label_fallback_matches += 1
        else:
            label_missing += 1

        idx = cached_id_to_idx.get(vid_str)
        if idx is None and '.' in vid_str:
            idx = cached_id_to_idx.get(base_id)

        if idx is not None and label is not None:

            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])

            if feat_parts:
                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                labels.append(label)
                valid_ids.append(vid)

    bio_feats = np.array(bio_feats_list)
    labels = np.array(labels)

    print(f"[FEATURES] Loaded bio features: {bio_feats.shape}")
    print(f"  Feature breakdown: cub(64) + dinuc(16) + cpb(256) + aa_freq(20) + bridge_dinuc(16) + adaptation(24) + zoonotic(7) = 403")
    print(f"  Matched {len(valid_ids)}/{len(ids)} samples")
    print(
        "  Label matches: "
        f"exact={label_exact_matches}, fallback={label_fallback_matches}, "
        f"missing={label_missing}, exact_zero_without_fallback={exact_zero_without_fallback}"
    )

    return bio_feats, labels, valid_ids


# Load SARS-CoV-2-related evaluation data.
def load_sars_data(bio_mean: np.ndarray, bio_std: np.ndarray) -> Optional[Dict]:
    """Load SARS-CoV-2-related evaluation data."""
    import pickle

    sars_meta_file = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
    sars_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "sars_features_with_ids.pkl")

    if not os.path.exists(sars_meta_file):
        print("  [WARNING] SARS-CoV-2 metadata not found")
        return None

    if not os.path.exists(sars_cache):
        print("  [WARNING] SARS-CoV-2 feature cache not found")
        return None


    df_sars = pd.read_csv(sars_meta_file, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    if 'Accession' in df_sars.columns:
        df_sars = df_sars.rename(columns={'Accession': 'ID'})
    if 'host_label' in df_sars.columns:
        df_sars = df_sars.rename(columns={'host_label': 'true_label'})
    elif 'label' in df_sars.columns:
        df_sars = df_sars.rename(columns={'label': 'true_label'})
    else:
        df_sars['true_label'] = 0
    id_to_label = dict(zip(df_sars['ID'].astype(str), df_sars['true_label']))


    print(f"  Loading SARS-CoV-2 features from: {sars_cache}")
    with open(sars_cache, 'rb') as f:
        cached = pickle.load(f)

    meta_ids = df_sars['ID'].tolist()


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        if '.' in str(sid):
            cached_id_to_idx[str(sid).split('.')[0]] = i


    bio_feats_list = []
    valid_ids = []
    valid_labels = []
    label_exact_matches = 0
    label_fallback_matches = 0
    label_default_zero = 0

    for vid in meta_ids:
        vid_str = str(vid)
        base_id = vid_str.split('.')[0]
        if vid_str in id_to_label:
            label = id_to_label.get(vid_str)
            label_exact_matches += 1
        elif base_id in id_to_label:
            label = id_to_label.get(base_id)
            label_fallback_matches += 1
        else:
            label = 0
            label_default_zero += 1
        idx = cached_id_to_idx.get(vid_str)
        if idx is None and '.' in vid_str:
            idx = cached_id_to_idx.get(base_id)

        if idx is not None:
            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])

            if feat_parts:
                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                valid_ids.append(vid)
                valid_labels.append(label)

    if len(bio_feats_list) == 0:
        print("  [WARNING] No SARS-CoV-2 features matched")
        return None

    bio_feats = np.array(bio_feats_list)
    labels = np.array(valid_labels)


    bio_feats = (bio_feats - bio_mean) / (bio_std + 1e-8)

    match_rate = len(valid_ids) / len(meta_ids) * 100
    print(f"  SARS-CoV-2: {len(labels)} samples (matched {len(valid_ids)}/{len(meta_ids)}, {match_rate:.1f}%)")
    print(f"  [INFO] Feature cache contains {len(cached_ids)} sequences")
    print(f"  [INFO] Unmatched samples are likely not present in the original FASTA file")
    print(
        "  Label matches: "
        f"exact={label_exact_matches}, fallback={label_fallback_matches}, "
        f"default_zero={label_default_zero}"
    )
    
    return {
        'bio_feats': torch.tensor(bio_feats).float(),
        'labels': labels,
        'ids': valid_ids
    }


# Load influenza evaluation data.
def load_influenza_data(bio_mean: np.ndarray, bio_std: np.ndarray) -> Optional[Dict]:
    """Load influenza evaluation data."""
    import pickle

    flu_meta_file = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")
    flu_cache = os.path.join(NEW_FEATURE_CACHE_DIR, "influenza_features_with_ids.pkl")

    if not os.path.exists(flu_meta_file):
        print("  [WARNING] Influenza metadata not found")
        return None

    if not os.path.exists(flu_cache):
        print("  [WARNING] Influenza feature cache not found")
        return None


    df_flu = pd.read_csv(flu_meta_file, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    if 'Accession' in df_flu.columns:
        df_flu = df_flu.rename(columns={'Accession': 'ID'})
    if 'host_label' in df_flu.columns:
        df_flu = df_flu.rename(columns={'host_label': 'true_label'})
    elif 'label' in df_flu.columns:
        df_flu = df_flu.rename(columns={'label': 'true_label'})
    else:
        df_flu['true_label'] = 0
    id_to_label = dict(zip(df_flu['ID'].astype(str), df_flu['true_label']))


    print(f"  Loading Influenza features from: {flu_cache}")
    with open(flu_cache, 'rb') as f:
        cached = pickle.load(f)

    meta_ids = df_flu['ID'].tolist()


    cached_ids = cached.get('ids', [])
    cached_id_to_idx = {str(sid): i for i, sid in enumerate(cached_ids)}
    for i, sid in enumerate(cached_ids):
        if '.' in str(sid):
            cached_id_to_idx[str(sid).split('.')[0]] = i


    bio_feats_list = []
    valid_ids = []
    valid_labels = []
    label_exact_matches = 0
    label_fallback_matches = 0
    label_default_zero = 0

    for vid in meta_ids:
        vid_str = str(vid)
        base_id = vid_str.split('.')[0]
        if vid_str in id_to_label:
            label = id_to_label.get(vid_str)
            label_exact_matches += 1
        elif base_id in id_to_label:
            label = id_to_label.get(base_id)
            label_fallback_matches += 1
        else:
            label = 0
            label_default_zero += 1
        idx = cached_id_to_idx.get(vid_str)
        if idx is None and '.' in vid_str:
            idx = cached_id_to_idx.get(base_id)

        if idx is not None:
            feat_parts = []
            for key in ['cub', 'dinuc', 'cpb', 'aa_freq', 'bridge_dinuc', 'adaptation', 'zoonotic']:
                if key in cached and cached[key] is not None:
                    feat_parts.append(cached[key][idx])

            if feat_parts:
                bio_feat = np.concatenate(feat_parts)
                bio_feats_list.append(bio_feat)
                valid_ids.append(vid)
                valid_labels.append(label)

    if len(bio_feats_list) == 0:
        print("  [WARNING] No Influenza features matched")
        return None

    bio_feats = np.array(bio_feats_list)
    labels = np.array(valid_labels)


    bio_feats = (bio_feats - bio_mean) / (bio_std + 1e-8)

    match_rate = len(valid_ids) / len(meta_ids) * 100
    print(f"  Influenza: {len(labels)} samples (matched {len(valid_ids)}/{len(meta_ids)}, {match_rate:.1f}%)")
    print(f"  [INFO] Feature cache contains {len(cached_ids)} sequences")
    print(f"  [INFO] Unmatched samples are likely not present in the original FASTA file")
    print(
        "  Label matches: "
        f"exact={label_exact_matches}, fallback={label_fallback_matches}, "
        f"default_zero={label_default_zero}"
    )
    
    return {
        'bio_feats': torch.tensor(bio_feats).float(),
        'labels': labels,
        'ids': valid_ids
    }




# Run one training epoch.
def train_epoch(model, loader, optimizer, device, prior=0.45, beta=0.0):
    """Run one training epoch."""
    model.train()
    total_loss = 0
    for bio_feats, labels in loader:
        bio_feats = bio_feats.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(bio_feats)

        loss = nnpu_probability_loss(logits, labels, prior, beta)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# Evaluate predictions or a model on the provided dataset.
@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate predictions or a model on the provided dataset."""
    model.eval()
    all_probs = []
    all_labels = []

    for bio_feats, labels in loader:
        bio_feats = bio_feats.to(device)
        logits = model(bio_feats)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    return np.array(all_probs), np.array(all_labels)


# Compute classification metrics for a prediction set.
def compute_metrics(y_true, y_pred, y_probs, threshold=0.5):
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

    print(f"  Threshold: {threshold:.3f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1: {metrics['f1']:.4f}")
    print(f"  AUC: {metrics['auc']:.4f}")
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
    print("Step 1: Loading data")
    print("="*60)

    df = load_data_and_labels()
    bio_feats, labels, ids = load_bio_features(df)


    global BIO_INPUT_DIM
    BIO_INPUT_DIM = bio_feats.shape[1]
    print(f"  Bio feature dimension: {BIO_INPUT_DIM}")


    if 'collection_year' in df.columns:
        id_col = df.columns[0]
        year_values = pd.to_numeric(df['collection_year'], errors='coerce')
        id_to_year = {}
        for seq_id, year in zip(df[id_col].astype(str), year_values):
            if pd.isna(year):
                continue
            year = int(year)
            id_to_year[seq_id] = year
            id_to_year.setdefault(seq_id.split('.')[0], year)

        years = []
        missing_year_ids = []
        for seq_id in ids:
            seq_id_str = str(seq_id)
            year = id_to_year.get(seq_id_str)
            if year is None:
                year = id_to_year.get(seq_id_str.split('.')[0])
            if year is None:
                missing_year_ids.append(seq_id_str)
                year = np.nan
            years.append(year)
        years = np.array(years, dtype=float)

        if missing_year_ids:
            print(f"  [WARNING] Missing collection_year for {len(missing_year_ids)} matched IDs")
            print(f"  Sample missing IDs: {missing_year_ids[:10]}")
    else:
        print("  [WARNING] No collection_year column, using random split")
        years = np.random.randint(2000, 2020, size=len(ids))

    train_mask = years <= TRAIN_YEAR_END
    val_mask = (years >= VAL_YEAR_START) & (years <= VAL_YEAR_END)
    test_mask = years > VAL_YEAR_END

    bio_train = bio_feats[train_mask]
    bio_val = bio_feats[val_mask]
    bio_test = bio_feats[test_mask]

    y_train = labels[train_mask]
    y_val = labels[val_mask]
    y_test = labels[test_mask]

    ids_train = [ids[i] for i in range(len(ids)) if train_mask[i]]
    ids_val = [ids[i] for i in range(len(ids)) if val_mask[i]]
    ids_test = [ids[i] for i in range(len(ids)) if test_mask[i]]

    print(f"\n[SPLIT] Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    print(f"  Train positive: {y_train.sum()}, Val positive: {y_val.sum()}, Test positive: {y_test.sum()}")


    print("\n" + "="*60)
    print("Step 2: Normalizing features")
    print("="*60)

    bio_mean, bio_std = compute_bio_norm_params(bio_train)

    bio_train_norm = normalize_bio(bio_train, bio_mean, bio_std)
    bio_val_norm = normalize_bio(bio_val, bio_mean, bio_std)
    bio_test_norm = normalize_bio(bio_test, bio_mean, bio_std)

    print(f"  Bio features normalized: mean={bio_mean.mean():.4f}, std={bio_std.mean():.4f}")


    bio_train_t = torch.tensor(bio_train_norm).float()
    bio_val_t = torch.tensor(bio_val_norm).float()
    bio_test_t = torch.tensor(bio_test_norm).float()

    y_train_t = torch.tensor(y_train).float()
    y_val_t = torch.tensor(y_val).float()
    y_test_t = torch.tensor(y_test).float()


    print("\n" + "="*60)
    print("Step 3: Creating data loaders")
    print("="*60)

    train_dataset = BioDataset(bio_train_t, y_train_t)
    val_dataset = BioDataset(bio_val_t, y_val_t)
    test_dataset = BioDataset(bio_test_t, y_test_t)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=BATCH_SIZE
    )

    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")


    print("\n" + "="*60)
    print("Step 4: Loading external validation data")
    print("="*60)

    sars_data = load_sars_data(bio_mean, bio_std)
    flu_data = load_influenza_data(bio_mean, bio_std)


    print("\n" + "="*60)
    print("Step 5: Creating model")
    print("="*60)

    model = BioClassifier(
        k_bio=BIO_INPUT_DIM,
        classifier_hidden=CLASSIFIER_HIDDEN,
        dropout=DROPOUT,
        verbose=True,
    ).to(device)

    print(f"  Using nnPU Loss with prior={PRIOR}, beta={BETA}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )


    print("\n" + "="*60)
    print("Step 6: Training")
    print("="*60)

    history = []

    best_val_loss = float('inf')
    best_state, best_epoch = None, 0
    select_from_epoch = max(1, NUM_EPOCHS - STABLE_TAIL + 1)

    print(f"  Epochs: {NUM_EPOCHS} (full run, select best val_loss from epoch {select_from_epoch}+)")
    print(f"  Loss: nnPU_cc (sigmoid surrogate, prior={PRIOR}, beta={BETA})")

    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, device, prior=PRIOR, beta=BETA)


        val_probs, val_labels = evaluate(model, val_loader, device)
        val_pred = (val_probs >= 0.5).astype(int)

        if len(np.unique(val_labels)) > 1:
            val_auc = roc_auc_score(val_labels, val_probs)
        else:
            val_auc = 0.5

        val_f1 = f1_score(val_labels, val_pred, zero_division=0)


        labeled_pos_mask = (val_labels == 1)
        recall_on_labeled = val_pred[labeled_pos_mask].mean() if labeled_pos_mask.sum() > 0 else 0.0
        pred_pos_rate = val_pred.mean() if len(val_pred) > 0 else 1e-8
        pu_metric = (recall_on_labeled ** 2) / max(pred_pos_rate, 1e-8)


        model.eval()
        val_loss = 0.0
        val_n = 0
        with torch.no_grad():
            for bio_feats, labels_b in val_loader:
                bio_feats, labels_b = bio_feats.to(device), labels_b.to(device)
                logits = model(bio_feats)
                loss = nnpu_probability_loss(logits, labels_b, PRIOR, BETA)
                val_loss += loss.item() * bio_feats.size(0)
                val_n += bio_feats.size(0)
        val_loss /= val_n


        sars_auc = 0.5
        if sars_data is not None:
            sars_probs, sars_labels = evaluate(
                model,
                torch.utils.data.DataLoader(
                    BioDataset(sars_data['bio_feats'], torch.tensor(sars_data['labels']).float()),
                    batch_size=BATCH_SIZE
                ),
                device
            )
            if len(np.unique(sars_labels)) > 1:
                sars_auc = roc_auc_score(sars_labels, sars_probs)


        flu_auc = 0.5
        if flu_data is not None:
            flu_probs, flu_labels = evaluate(
                model,
                torch.utils.data.DataLoader(
                    BioDataset(flu_data['bio_feats'], torch.tensor(flu_data['labels']).float()),
                    batch_size=BATCH_SIZE
                ),
                device
            )
            if len(np.unique(flu_labels)) > 1:
                flu_auc = roc_auc_score(flu_labels, flu_probs)

        scheduler.step(val_auc)


        ep = epoch + 1
        selected_tag = ""
        if ep >= select_from_epoch and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            selected_tag = " ★BEST"

        pred_pos_ratio = (val_probs >= 0.5).mean()
        print(f"  Epoch {ep:3d} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}{selected_tag}")
        print(f"            | PU_metric={pu_metric:.4f} | SARS AUC={sars_auc:.4f} | Flu AUC={flu_auc:.4f}")
        print(f"            | val_pred_pos={pred_pos_ratio:.1%} | val_prob_mean={val_probs.mean():.3f}")

        history.append({
            'epoch': ep,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_auc': val_auc,
            'val_f1': val_f1,
            'pu_metric': pu_metric,
            'sars_auc': sars_auc,
            'flu_auc': flu_auc
        })


    if best_state:
        model.load_state_dict(best_state)
        print(f"\n[TRAIN] Using best val_loss model: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
    else:
        print(f"\n[TRAIN] WARNING: No model selected from stable region, using last epoch")


    print("\n" + "="*60)
    print("Step 7: Final Evaluation")
    print("="*60)

    print("  Using best val_loss model")


    val_probs, val_labels = evaluate(model, val_loader, device)
    val_pred = (val_probs >= 0.5).astype(int)


    print("\n[TEST SET]")
    test_probs, test_labels = evaluate(model, test_loader, device)
    test_pred = (test_probs >= 0.5).astype(int)
    test_metrics = compute_metrics(test_labels, test_pred, test_probs, threshold=0.5)


    if len(np.unique(test_labels)) > 1:
        fpr, tpr, thresholds = roc_curve(test_labels, test_probs)
        f1_scores = []
        for thresh in thresholds:
            pred = (test_probs >= thresh).astype(int)
            f1_scores.append(f1_score(test_labels, pred, zero_division=0))
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        print(f"\n[TEST SET - Optimal Threshold]")
        test_pred_opt = (test_probs >= optimal_threshold).astype(int)
        test_metrics_opt = compute_metrics(test_labels, test_pred_opt, test_probs, threshold=optimal_threshold)
    else:
        optimal_threshold = 0.5
        test_metrics_opt = test_metrics


    sars_metrics = None
    sars_pred_final = None
    sars_probs_final = None
    sars_labels_final = None

    if sars_data is not None:
        print("\n[SARS-CoV-2]")
        sars_probs_final, sars_labels_final = evaluate(
            model,
            torch.utils.data.DataLoader(
                BioDataset(sars_data['bio_feats'], torch.tensor(sars_data['labels']).float()),
                batch_size=BATCH_SIZE
            ),
            device
        )
        sars_pred_final = (sars_probs_final >= optimal_threshold).astype(int)
        sars_metrics = compute_metrics(sars_labels_final, sars_pred_final, sars_probs_final, threshold=optimal_threshold)


    flu_metrics = None
    flu_pred_final = None
    flu_probs_final = None
    flu_labels_final = None

    if flu_data is not None:
        print("\n[Influenza]")
        flu_probs_final, flu_labels_final = evaluate(
            model,
            torch.utils.data.DataLoader(
                BioDataset(flu_data['bio_feats'], torch.tensor(flu_data['labels']).float()),
                batch_size=BATCH_SIZE
            ),
            device
        )
        flu_pred_final = (flu_probs_final >= optimal_threshold).astype(int)
        flu_metrics = compute_metrics(flu_labels_final, flu_pred_final, flu_probs_final, threshold=optimal_threshold)


    print("\n" + "="*60)
    print("Step 8: Saving results")
    print("="*60)


    torch.save({
        'model_state_dict': model.state_dict(),
        'k_bio': BIO_INPUT_DIM,
        'classifier_hidden': CLASSIFIER_HIDDEN,
        'optimal_threshold': optimal_threshold,
        'bio_mean': bio_mean,
        'bio_std': bio_std,
    }, os.path.join(OUTPUT_DIR, "bio_classifier.pt"))


    pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, "training_history.csv"), index=False)


    results_rows = [
        {'Split': 'Test', 'Threshold': 0.5, 'AUC': test_metrics['auc'], 'F1': test_metrics['f1']},
        {'Split': 'Test_Optimal', 'Threshold': optimal_threshold, 'AUC': test_metrics_opt['auc'], 'F1': test_metrics_opt['f1']},
    ]
    if sars_metrics is not None:
        results_rows.append({
            'Split': 'SARS-CoV-2', 'Threshold': optimal_threshold,
            'AUC': sars_metrics['auc'], 'F1': sars_metrics['f1']
        })
    if flu_metrics is not None:
        results_rows.append({
            'Split': 'Influenza', 'Threshold': optimal_threshold,
            'AUC': flu_metrics['auc'], 'F1': flu_metrics['f1']
        })
    pd.DataFrame(results_rows).to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)


    train_probs, _ = evaluate(model, train_loader, device)
    train_pred = (train_probs >= optimal_threshold).astype(int)


    val_pred_opt = (val_probs >= optimal_threshold).astype(int)


    print(f"\n[DEBUG] Saving predictions:")
    print(f"  Train: ids={len(ids_train)}, pred={len(train_pred)}, probs={len(train_probs)}, labels={len(y_train)}")
    print(f"  Val: ids={len(ids_val)}, pred={len(val_pred_opt)}, probs={len(val_probs)}, labels={len(y_val)}")
    print(f"  Test: ids={len(ids_test)}, pred={len(test_pred_opt)}, probs={len(test_probs)}, labels={len(test_labels)}")

    for name, ids_s, pred, probs, y_t in [
        ("train", ids_train, train_pred, train_probs, y_train),
        ("val", ids_val, val_pred_opt, val_probs, y_val),
        ("test", ids_test, test_pred_opt, test_probs, test_labels)
    ]:

        min_len = min(len(ids_s), len(pred), len(probs), len(y_t))
        if min_len != len(ids_s):
            print(f"  [WARNING] {name}: Length mismatch, truncating to {min_len}")

        pd.DataFrame({
            'ID': ids_s[:min_len],
            'true_label': y_t[:min_len],
            'pred': pred[:min_len],
            'prob_human': probs[:min_len]
        }).to_csv(os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"), index=False)

    if sars_data is not None and sars_pred_final is not None:
        pd.DataFrame({
            'ID': sars_data['ids'], 'true_label': sars_labels_final,
            'pred': sars_pred_final, 'prob_human': sars_probs_final
        }).to_csv(os.path.join(OUTPUT_DIR, "sars_predictions.csv"), index=False)

    if flu_data is not None and flu_pred_final is not None:
        pd.DataFrame({
            'ID': flu_data['ids'], 'true_label': flu_labels_final,
            'pred': flu_pred_final, 'prob_human': flu_probs_final
        }).to_csv(os.path.join(OUTPUT_DIR, "flu_predictions.csv"), index=False)

    print(f"\n[SAVE] Results saved to: {OUTPUT_DIR}")
    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()

