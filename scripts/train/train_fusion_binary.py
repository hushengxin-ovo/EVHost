# Data provenance: 000_supplementary_table_2.txt and 000_supplementary_table_4.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the EVHost fusion classifier with binary supervision.

Inputs are mean-pooled Evo2 embeddings, genomic feature caches, and metadata
labels from the BERT-infect past subset (000_supplementary_table_2.txt,
skiprows=4, dataset == 'past'), the same source as the nnPU training script.
The model architecture matches the nnPU fusion model.
"""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evhost.models import FusionClassifier, binary_ce_loss
from evhost.utils import (
    get_config,
    set_seed,
    load_bio_features_by_ids,
    concat_bio_features,
    compute_bio_norm_params,
    normalize_bio,
    FusionDataset,
    predict_with_model,
    find_optimal_threshold,
    evaluate,
)

CONFIG = get_config()

# Workflow overview:
# 1. Load past embeddings, metadata labels, and genomic feature caches.
# 2. Train the same fusion architecture with binary cross-entropy.
# 3. Save selected checkpoints and evaluation outputs.


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["LOCAL_RANK"] = "0"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import gc
import pickle
import math
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, roc_auc_score,
    precision_score, classification_report, confusion_matrix
)




# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_unified_fusion_with_biomlp_binary")


EMBEDDING_DIR = os.path.join(CONFIG["data_root"], "embeddings")
PAST_EMB_PATH = os.path.join(EMBEDDING_DIR, "all_past_embeddings.npz")


NEW_FEATURE_CACHE_DIR = os.path.join(CONFIG["data_root"], "features")


# Feature and model dimensions. These values must match the generated caches and checkpoints.
HIDDEN_DIM = 1920  # Evo2 mean-pooled embedding dim


CUB_DIM = 64
DINUC_DIM = 16
CPB_DIM = 256
CPB_COMPRESSED_DIM = 64
AA_FREQ_DIM = 20
BRIDGE_DINUC_DIM = 16
ADAPTATION_DIM = 24
ZOONOTIC_DIM = 7
NON_CPB_DIM = CUB_DIM + DINUC_DIM + AA_FREQ_DIM + BRIDGE_DINUC_DIM + ADAPTATION_DIM + ZOONOTIC_DIM  # 147
BIO_TOTAL_DIM = CPB_COMPRESSED_DIM + NON_CPB_DIM  # 64 + 147 = 211


EVO_REDUCED_DIM = 512
D_BIO = 256
BIO_HIDDEN = 256
FUSION_HIDDEN = 512     # fusion MLP hidden dim


EVO_DROPOUT = 0.4    # Evo reducer dropout
HEAD_DROPOUT = 0.45  # fusion head dropout
BIO_DROPOUT = 0.3    # BioMLP dropout


# Training, splitting, and reproducibility settings.
EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 5e-3
BATCH_SIZE = 64
MIN_DELTA = 5e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 0.8
LABEL_SMOOTHING = 0.0
STABLE_TAIL = 15


EVO_LR = 5e-5
BIO_LR = 3e-4
HEAD_LR = 1e-4       # Fusion Head


# Paper terminology: the model-selection window (2015-2017) is the union of the
# `val` mask (2015-2016, validation loss and checkpoint selection) and the
# `test` mask (2017 records, monitored only). The paper's post-2018 prediction
# benchmark is evaluated by the separate prediction scripts.
TRAIN_YEAR_END = 2014
VAL_YEAR_START = 2015
VAL_YEAR_END = 2016
RANDOM_SEED = 42


SARS_COV2_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
SARS_EMB_PATH = os.path.join(EMBEDDING_DIR, "sarbecovirus_future/future_embeddings.npz")

CLASS_NAMES = ["Non-Human", "Human"]


# Load embeddings, labels, IDs, and split metadata.
def load_embeddings_and_labels():
    """Load embeddings, labels, IDs, and split metadata."""
    print("\n" + "="*60)
    print("Loading mean-pooled embeddings and labels")
    print("="*60)


    print(f"[1/3] Loading embeddings from: {PAST_EMB_PATH}")
    past_data = np.load(PAST_EMB_PATH)
    embeddings = past_data['embeddings']  # (N, 1920)
    ids = past_data['ids']
    print(f"  Loaded {len(ids)} embeddings, shape={embeddings.shape}")


    print(f"[2/3] Loading labels from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    df['Species'] = df['Species'].astype(str).str.strip()
    df['Host'] = df['Host'].astype(str).str.strip()
    df = df[df['Species'] != 'Unknown'].copy()

    if 'dataset' in df.columns:
        df = df[df['dataset'] == 'past'].copy()

    df['label'] = df['Host'].apply(lambda h: 1 if 'human' in str(h).lower() or 'homo sapiens' in str(h).lower() else 0)


    if 'collection_year' in df.columns:
        df['year'] = pd.to_numeric(df['collection_year'], errors='coerce')
    else:
        def extract_year(date_str):
            try:
                if pd.isna(date_str): return None
                date_str = str(date_str)
                if '-' in date_str:
                    parts = date_str.split('-')
                    for part in parts:
                        if part.isdigit():
                            if len(part) == 4: return int(part)
                            elif len(part) == 2:
                                year = int(part)
                                return 2000 + year if year < 50 else 1900 + year
                    return int(parts[0]) if parts[0].isdigit() else None
                elif '/' in date_str:
                    parts = date_str.split('/')
                    year = int(parts[-1]) if parts[-1].isdigit() else None
                    if year and year < 100: year = 2000 + year if year < 50 else 1900 + year
                    return year
                elif len(date_str) == 4 and date_str.isdigit():
                    return int(date_str)
            except: return None
            return None
        df['year'] = df['Collection_Date'].apply(extract_year)

    id_col = df.columns[0]
    id_to_label = dict(zip(df[id_col].astype(str), df['label']))
    id_to_year = dict(zip(df[id_col].astype(str), df['year']))


    print(f"[3/3] Matching IDs...")
    labels, years, valid_indices, valid_ids = [], [], [], []
    for i, seq_id in enumerate(ids):
        seq_id_str = str(seq_id)
        label = id_to_label.get(seq_id_str) or id_to_label.get(seq_id_str.split('.')[0])
        year = id_to_year.get(seq_id_str) or id_to_year.get(seq_id_str.split('.')[0])
        if label is not None and year is not None:
            labels.append(label)
            years.append(year)
            valid_indices.append(i)
            valid_ids.append(seq_id_str)

    embeddings = embeddings[valid_indices]
    labels = np.array(labels)
    years = np.array(years)


    train_mask = years <= TRAIN_YEAR_END
    val_mask = (years >= VAL_YEAR_START) & (years <= VAL_YEAR_END)
    test_mask = years > VAL_YEAR_END

    print(f"  Matched {len(labels)} samples")
    print(f"  Train (<=={TRAIN_YEAR_END}): {train_mask.sum()} (Human: {labels[train_mask].sum()})")
    print(f"  Val ({VAL_YEAR_START}-{VAL_YEAR_END}): {val_mask.sum()} (Human: {labels[val_mask].sum()})")
    print(f"  Test (>{VAL_YEAR_END}): {test_mask.sum()} (Human: {labels[test_mask].sum()})")

    splits = {}
    for name, mask in [('train', train_mask), ('val', val_mask), ('test', test_mask)]:
        splits[name] = {
            'embeddings': embeddings[mask],
            'labels': labels[mask],
            'ids': [valid_ids[i] for i in range(len(valid_ids)) if mask[i]],
        }

    return splits


# Load SARS-CoV-2-related evaluation data.
def load_sars_data(cpb_mean, cpb_std, non_cpb_mean, non_cpb_std):
    """Load SARS-CoV-2-related evaluation data."""
    print("\n[SARS] Loading SARS-CoV-2 data...")

    if not os.path.exists(SARS_EMB_PATH):
        print(f"  [WARNING] SARS embedding not found: {SARS_EMB_PATH}")
        return None

    sars_data = np.load(SARS_EMB_PATH)
    embeddings = sars_data['embeddings']  # (N, 1920)
    ids = sars_data['ids']

    if not os.path.exists(SARS_COV2_META_PATH):
        print(f"  [WARNING] SARS meta not found: {SARS_COV2_META_PATH}")
        return None

    sars_meta = pd.read_csv(SARS_COV2_META_PATH, sep='\t', skiprows=4, encoding='latin-1')
    sars_meta = sars_meta.rename(columns={'Accession': 'ID', 'host_label': 'true_label'})
    id_to_label = dict(zip(sars_meta['ID'].astype(str), sars_meta['true_label']))
    labels = np.array([id_to_label.get(str(sid), id_to_label.get(str(sid).split('.')[0], 0)) for sid in ids])

    print(f"  SARS-CoV-2: {len(labels)} samples (Human: {labels.sum()})")

    # Bio features
    sars_feature_path = os.path.join(NEW_FEATURE_CACHE_DIR, "sars_features_with_ids.pkl")
    print(f"  [SARS] Loading bio features for SARS-CoV-2 from: {sars_feature_path}")
    sars_features = load_bio_features_by_ids(sars_feature_path, [str(s) for s in ids])
    sars_cpb, sars_non_cpb = concat_bio_features(sars_features)
    sars_cpb_norm = normalize_bio(sars_cpb, cpb_mean, cpb_std)
    sars_non_cpb_norm = normalize_bio(sars_non_cpb, non_cpb_mean, non_cpb_std)

    return {
        'embeddings': torch.from_numpy(embeddings).float(),
        'cpb_feats': torch.from_numpy(sars_cpb_norm).float(),
        'non_cpb_feats': torch.from_numpy(sars_non_cpb_norm).float(),
        'labels': labels,
        'ids': [str(s) for s in ids],
    }


# Run model inference for SARS-CoV-2-related sequences.
def predict_sars(model, sars_data, device):
    """Run model inference for SARS-CoV-2-related sequences."""
    model.eval()
    dataset = torch.utils.data.TensorDataset(
        sars_data['embeddings'], sars_data['cpb_feats'], sars_data['non_cpb_feats'],
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE)
    all_probs = []
    with torch.no_grad():
        for emb, cpb, non_cpb in loader:
            logits = model(emb.to(device), cpb.to(device), non_cpb.to(device))
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
    return np.array(all_probs)


# Train the model and return checkpoints, metrics, and predictions.
def train_model(
    model: FusionClassifier,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    sars_data: Optional[Dict],
    epochs: int, weight_decay: float, warmup_epochs: int,
    device: str,
    checkpoint_dir: Optional[str] = None,
) -> Tuple[nn.Module, float, Dict, Optional[Dict], float, float, float]:
    """Train the model and return checkpoints, metrics, and predictions."""
    model = model.to(device)


    STABLE_WINDOW = 10
    STABLE_CV_THRESH = 0.03
    STABLE_MIN_EPOCH = 20
    select_from_epoch = max(1, epochs - STABLE_TAIL + 1)


    n_pos, n_total = 0, 0
    for _, _, _, yb in train_loader:
        n_pos += yb.sum().item()
        n_total += len(yb)
    n_neg = n_total - n_pos
    print(f"  Class balance: pos={int(n_pos)}, neg={int(n_neg)}, ratio={n_neg/max(n_pos,1):.2f}")


    optimizer = torch.optim.AdamW([
        {'params': model.evo_reducer.parameters(), 'lr': EVO_LR, 'weight_decay': weight_decay * 2.0},
        {'params': model.cpb_compressor.parameters(), 'lr': BIO_LR, 'weight_decay': weight_decay},
        {'params': model.bio.parameters(), 'lr': BIO_LR, 'weight_decay': weight_decay},
        {'params': model.head.parameters(), 'lr': HEAD_LR, 'weight_decay': weight_decay},
    ])

    # Warmup + CosineAnnealing
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)


    best_val_loss, best_val_auc, best_state, best_epoch = float('inf'), 0.0, None, 0
    stable_state, stable_epoch, stable_val_auc, stable_composite = None, 0, 0.0, -float('inf')
    best_sars_score, best_sars_state, best_sars_auc, best_sars_gap = -float('inf'), None, 0.5, 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_auc': [], 'val_f1': [], 'val_composite': []}

    print(f"\n[TRAIN] MeanPool Fusion Binary (val_loss selection)")
    print(f"  Epochs: {epochs} (full run), Warmup: {warmup_epochs}")
    print(f"  Model selection: lowest val_loss in last {STABLE_TAIL} epochs (epoch {select_from_epoch}+)")
    print(f"  Learning Rates: Evo={EVO_LR}, Bio={BIO_LR}, Head={HEAD_LR}")
    print(f"  Weight Decay: {weight_decay} (Evo: {weight_decay * 2.0})")
    print(f"  Dropout: Evo={EVO_DROPOUT}, Head={HEAD_DROPOUT}, Bio={BIO_DROPOUT}, GradClip={GRAD_CLIP}")

    for ep in range(1, epochs + 1):
        model.train()
        train_loss, train_samples = 0.0, 0

        for emb, cpb, non_cpb, yb in train_loader:
            emb, cpb, non_cpb, yb = emb.to(device), cpb.to(device), non_cpb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(emb, cpb, non_cpb)
            loss = binary_ce_loss(logits, yb, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_loss += loss.item() * emb.size(0)
            train_samples += emb.size(0)

        train_loss /= train_samples
        scheduler.step()


        model.eval()
        val_loss, val_samples, val_probs, val_labels = 0.0, 0, [], []
        with torch.no_grad():
            for emb, cpb, non_cpb, yb in val_loader:
                emb, cpb, non_cpb, yb = emb.to(device), cpb.to(device), non_cpb.to(device), yb.to(device)
                logits = model(emb, cpb, non_cpb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                val_loss += loss.item() * emb.size(0)
                val_samples += emb.size(0)
                val_probs.extend(torch.sigmoid(logits).cpu().numpy())
                val_labels.extend(yb.cpu().numpy())

        val_loss /= val_samples
        val_auc = roc_auc_score(val_labels, val_probs)
        val_preds = (np.array(val_probs) >= 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        val_precision = precision_score(val_labels, val_preds, zero_division=0)
        val_recall = recall_score(val_labels, val_preds, zero_division=0)
        val_composite = 0.6 * val_auc + 0.4 * val_f1


        sars_auc, sars_gap = 0.5, 0
        if sars_data is not None:
            try:
                sars_probs = predict_sars(model, sars_data, device)
                sars_probs = np.nan_to_num(sars_probs, nan=0.5)
                sars_labels = sars_data['labels']
                if len(np.unique(sars_labels)) > 1:
                    sars_auc = roc_auc_score(sars_labels, sars_probs)
                human_prob = sars_probs[sars_labels == 1].mean() if (sars_labels == 1).sum() > 0 else 0
                nonhuman_prob = sars_probs[sars_labels == 0].mean() if (sars_labels == 0).sum() > 0 else 0
                sars_gap = human_prob - nonhuman_prob
                sars_score = (sars_gap * 20 + (sars_auc - 0.5) * 2) if sars_gap > 0 else (sars_gap * 5 + (sars_auc - 0.5))
                if sars_score > best_sars_score:
                    best_sars_score = sars_score
                    best_sars_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_sars_auc, best_sars_gap = sars_auc, sars_gap
            except Exception as e:
                print(f"    Warning: SARS evaluation failed: {e}")

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_auc)
        history['val_f1'].append(val_f1)
        history['val_composite'].append(val_composite)


        selected_tag = ""
        if ep >= select_from_epoch and val_loss < best_val_loss:
            best_val_loss, best_val_auc, best_epoch = val_loss, val_auc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            selected_tag = " *BEST"
            if checkpoint_dir is not None:
                torch.save({
                    'epoch': ep, 'model_state_dict': best_state,
                    'val_loss': val_loss,
                    'val_auc': val_auc, 'val_f1': val_f1, 'val_composite': val_composite,
                }, os.path.join(checkpoint_dir, "checkpoint_best_val_loss.pt"))


        is_stable = False
        cv = float('inf')
        if ep >= STABLE_MIN_EPOCH and len(history['val_loss']) >= STABLE_WINDOW:
            recent = history['val_loss'][-STABLE_WINDOW:]
            w_mean, w_std = np.mean(recent), np.std(recent)
            cv = w_std / w_mean if w_mean > 0 else float('inf')
            is_stable = cv < STABLE_CV_THRESH

        if is_stable and val_composite >= stable_composite:
            stable_composite, stable_val_auc, stable_epoch = val_composite, val_auc, ep
            stable_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_dir is not None:
                torch.save({
                    'epoch': ep, 'model_state_dict': stable_state,
                    'val_auc': val_auc, 'val_f1': val_f1, 'val_composite': val_composite,
                    'val_loss': val_loss, 'cv': cv,
                    'sars_auc': sars_auc, 'sars_gap': sars_gap,
                }, os.path.join(checkpoint_dir, "checkpoint_stable.pt"))

        stable_tag = " ★STABLE" if is_stable else ""
        if ep % 5 == 0 or ep <= 5 or selected_tag:
            print(f"  Epoch {ep:3d} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f} | P={val_precision:.4f} R={val_recall:.4f}")
            best_loss_text = f"{best_val_loss:.4f}@{best_epoch}" if best_state is not None else "N/A"
            print(f"            | composite={val_composite:.4f} | best_val_loss={best_loss_text}{selected_tag}")
            print(f"            | SARS AUC={sars_auc:.4f}, Gap={sars_gap:.4f}")


    if best_state is not None:
        print(f"\n[TRAIN] Using best val_loss model: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
        model.load_state_dict(best_state)
    else:
        print(f"\n[TRAIN] WARNING: No model selected from stable tail, using last epoch weights")

    return model, best_val_auc, history, best_sars_state, best_sars_score, best_sars_auc, best_sars_gap


# ================= Main =================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Mode: MeanPool Fusion Binary Classification (BCE)")


    print("\n" + "="*60)
    print("Step 1: Loading embeddings and labels")
    print("="*60)
    splits = load_embeddings_and_labels()


    print("\n" + "="*60)
    print("Step 2: Loading bio features")
    print("="*60)
    all_ids = splits['train']['ids'] + splits['val']['ids'] + splits['test']['ids']
    past_feature_path = os.path.join(NEW_FEATURE_CACHE_DIR, "past_features_with_ids.pkl")
    print(f"  Loading bio features for all_past from: {past_feature_path}")
    bio_features = load_bio_features_by_ids(past_feature_path, all_ids)
    cpb_all, non_cpb_all = concat_bio_features(bio_features)

    n_train = len(splits['train']['ids'])
    n_val = len(splits['val']['ids'])


    cpb_mean, cpb_std = compute_bio_norm_params(cpb_all[:n_train])
    non_cpb_mean, non_cpb_std = compute_bio_norm_params(non_cpb_all[:n_train])

    cpb_train = normalize_bio(cpb_all[:n_train], cpb_mean, cpb_std)
    cpb_val = normalize_bio(cpb_all[n_train:n_train+n_val], cpb_mean, cpb_std)
    cpb_test = normalize_bio(cpb_all[n_train+n_val:], cpb_mean, cpb_std)

    non_cpb_train = normalize_bio(non_cpb_all[:n_train], non_cpb_mean, non_cpb_std)
    non_cpb_val = normalize_bio(non_cpb_all[n_train:n_train+n_val], non_cpb_mean, non_cpb_std)
    non_cpb_test = normalize_bio(non_cpb_all[n_train+n_val:], non_cpb_mean, non_cpb_std)

    del bio_features, cpb_all, non_cpb_all
    gc.collect()


    print("\n" + "="*60)
    print("Step 3: Loading SARS-CoV-2 data")
    print("="*60)
    sars_data = load_sars_data(cpb_mean, cpb_std, non_cpb_mean, non_cpb_std)
    if sars_data is not None:
        print(f"  SARS-CoV-2: {len(sars_data['labels'])} samples (Human: {sars_data['labels'].sum()})")


    print("\n" + "="*60)
    print("Step 4: Training")
    print("="*60)

    set_seed(RANDOM_SEED)
    checkpoint_dir = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    k_bio = BIO_TOTAL_DIM  # 211

    train_loader = torch.utils.data.DataLoader(
        FusionDataset(splits['train']['embeddings'], cpb_train, non_cpb_train, splits['train']['labels']),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        FusionDataset(splits['val']['embeddings'], cpb_val, non_cpb_val, splits['val']['labels']),
        batch_size=BATCH_SIZE
    )

    model = FusionClassifier(
        d_evo=HIDDEN_DIM, k_bio=k_bio, d_bio=D_BIO,
        fusion_hidden=FUSION_HIDDEN, evo_reduced_dim=EVO_REDUCED_DIM,
        evo_dropout=EVO_DROPOUT, head_dropout=HEAD_DROPOUT, bio_dropout=BIO_DROPOUT,
    )

    model, best_val_auc, history, best_sars_state, best_sars_score, best_sars_auc, best_sars_gap = train_model(
        model, train_loader, val_loader, sars_data,
        EPOCHS, WEIGHT_DECAY, WARMUP_EPOCHS, device,
        checkpoint_dir=checkpoint_dir,
    )

    if best_sars_state is not None:
        print(f"\n  Best SARS model: Score={best_sars_score:.4f}, AUC={best_sars_auc:.4f}, Gap={best_sars_gap:.4f}")

    print("\n" + "="*60)
    print("Step 5: Saving models")
    print("="*60)

    val_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    save_dict = {
        'model_state_dict': val_best_state,
        'd_evo': HIDDEN_DIM, 'k_bio': k_bio, 'd_bio': D_BIO,
        'fusion_hidden': FUSION_HIDDEN, 'evo_reduced_dim': EVO_REDUCED_DIM,
        'cpb_mean': cpb_mean, 'cpb_std': cpb_std,
        'non_cpb_mean': non_cpb_mean, 'non_cpb_std': non_cpb_std,
    }
    torch.save(save_dict, os.path.join(OUTPUT_DIR, "evhost_best.pt"))

    if best_sars_state is not None:
        save_dict_sars = dict(save_dict)
        save_dict_sars['model_state_dict'] = best_sars_state
        torch.save(save_dict_sars, os.path.join(OUTPUT_DIR, "fusion_classifier_sars_best.pt"))

    print("\n" + "="*60)
    print("Step 6: Final Evaluation")
    print("="*60)

    model = model.to(device)
    y_train, y_val, y_test = splits['train']['labels'], splits['val']['labels'], splits['test']['labels']

    train_probs = predict_with_model(model, splits['train']['embeddings'], cpb_train, non_cpb_train,
                                     batch_size=BATCH_SIZE, device=device)
    val_probs = predict_with_model(model, splits['val']['embeddings'], cpb_val, non_cpb_val,
                                   batch_size=BATCH_SIZE, device=device)
    test_probs = predict_with_model(model, splits['test']['embeddings'], cpb_test, non_cpb_test,
                                    batch_size=BATCH_SIZE, device=device)
    train_pred = (train_probs >= 0.5).astype(int)
    val_pred = (val_probs >= 0.5).astype(int)
    test_pred = (test_probs >= 0.5).astype(int)

    optimal_threshold, _ = find_optimal_threshold(y_val, val_probs)
    test_pred_opt = (test_probs >= optimal_threshold).astype(int)

    print("\nTEST SET RESULTS (threshold=0.5)")
    test_metrics = evaluate(y_test, test_pred, test_probs, 0.5, CLASS_NAMES)

    print(f"\nTEST SET RESULTS (threshold={optimal_threshold:.2f})")
    test_metrics_opt = evaluate(y_test, test_pred_opt, test_probs, optimal_threshold, CLASS_NAMES)

    if sars_data is not None:
        sars_probs_final = predict_sars(model, sars_data, device)
        sars_probs_final = np.nan_to_num(sars_probs_final, nan=0.5)
        print("\nSARS-CoV-2 RESULTS")
        evaluate(sars_data['labels'], (sars_probs_final >= optimal_threshold).astype(int), sars_probs_final, optimal_threshold, CLASS_NAMES)

    def print_calibration_stats(name, y_true, y_prob):
        human_probs = y_prob[y_true == 1]
        nonhuman_probs = y_prob[y_true == 0]
        print(f"\n{name}: Human mean={human_probs.mean():.4f}, Non-Human mean={nonhuman_probs.mean():.4f}, "
              f"Gap={human_probs.mean() - nonhuman_probs.mean():.4f}, AUC={roc_auc_score(y_true, y_prob):.4f}")

    print_calibration_stats("Train", y_train, train_probs)
    print_calibration_stats("Test", y_test, test_probs)
    if sars_data is not None:
        print_calibration_stats("SARS-CoV-2", sars_data['labels'], sars_probs_final)

    save_dict['optimal_threshold'] = optimal_threshold
    save_dict['model_state_dict'] = val_best_state
    torch.save(save_dict, os.path.join(OUTPUT_DIR, "fusion_classifier.pt"))


    results_rows = [
        {'Split': 'Train', 'Threshold': 0.5, 'AUC': roc_auc_score(y_train, train_probs), 'F1': f1_score(y_train, train_pred)},
        {'Split': 'Val', 'Threshold': 0.5, 'AUC': roc_auc_score(y_val, val_probs), 'F1': f1_score(y_val, val_pred)},
        {'Split': 'Test', 'Threshold': 0.5, 'AUC': test_metrics['auc'], 'F1': test_metrics['f1']},
        {'Split': 'Test_Optimal', 'Threshold': optimal_threshold, 'AUC': test_metrics_opt['auc'], 'F1': test_metrics_opt['f1']},
    ]
    if sars_data is not None:
        sars_auc_final = roc_auc_score(sars_data['labels'], sars_probs_final) if len(np.unique(sars_data['labels'])) > 1 else 0.5
        results_rows.append({'Split': 'SARS-CoV-2', 'Threshold': optimal_threshold, 'AUC': sars_auc_final,
                             'F1': f1_score(sars_data['labels'], (sars_probs_final >= optimal_threshold).astype(int), zero_division=0)})
    pd.DataFrame(results_rows).to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, "training_history.csv"), index=False)


    for name, ids_s, pred, probs, y_t in [
        ("train", splits['train']['ids'], train_pred, train_probs, y_train),
        ("val", splits['val']['ids'], val_pred, val_probs, y_val),
        ("test", splits['test']['ids'], test_pred, test_probs, y_test),
    ]:
        pd.DataFrame({'ID': ids_s, 'true_label': y_t, 'pred': pred, 'prob_human': probs}).to_csv(
            os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"), index=False)

    if sars_data is not None:
        pd.DataFrame({
            'ID': sars_data['ids'], 'true_label': sars_data['labels'],
            'pred': (sars_probs_final >= optimal_threshold).astype(int), 'prob_human': sars_probs_final,
        }).to_csv(os.path.join(OUTPUT_DIR, "sars_predictions.csv"), index=False)

    print(f"\n[SAVE] Results saved to: {OUTPUT_DIR}")
    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()

