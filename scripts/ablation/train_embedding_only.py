# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train an embedding-only ablation model using mean-pooled Evo2 embeddings."""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load Evo2 embeddings and metadata labels without genomic features.
# 2. Train an embedding-only MLP baseline with nnPU loss.
# 3. Save ablation metrics, predictions, and model checkpoint.


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["LOCAL_RANK"] = "0"

import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm

from evhost.models import EmbeddingClassifier, nnpu_probability_loss
from evhost.utils import set_seed


EMBEDDING_DIR = os.path.join(CONFIG["data_root"], "embeddings")
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
SARS_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_embedding_only")

# Feature and model dimensions. These values must match the generated caches and checkpoints.
HIDDEN_DIM = 1920
# Training, splitting, and reproducibility settings.
# Paper terminology: the model-selection window (2015-2017) is the union of the
# `val` mask (2015-2016, validation loss and checkpoint selection) and the
# `test` mask (2017 records, monitored only). The paper's post-2018 prediction
# benchmark is evaluated by the separate prediction scripts.
TRAIN_YEAR_END = 2014
VAL_YEAR_START = 2015
VAL_YEAR_END = 2016
RANDOM_SEED = 42


CLASS_PRIOR = 0.62
EPOCHS = 40
LR = 1e-4
WEIGHT_DECAY = 3e-3
BATCH_SIZE = 64
GRAD_CLIP = 0.8
NNPU_BETA = 0.1


STABLE_TAIL = 15




# Parse a collection year from a metadata value.
def extract_year(date_str):
    """Parse a collection year from a metadata value."""
    try:
        if pd.isna(date_str):
            return None
        date_str = str(date_str)
        if '-' in date_str:
            parts = date_str.split('-')
            for part in parts:
                if part.isdigit():
                    if len(part) == 4:
                        return int(part)
                    elif len(part) == 2:
                        year = int(part)
                        return 2000 + year if year < 50 else 1900 + year
            return int(parts[0]) if parts[0].isdigit() else None
        elif '/' in date_str:
            parts = date_str.split('/')
            year = int(parts[-1]) if len(parts[-1]) == 4 else int(parts[0])
            return year
        elif len(date_str) == 4 and date_str.isdigit():
            return int(date_str)
    except:
        return None
    return None


# Load input data for model training or evaluation.
def load_data():
    """Load input data for model training or evaluation."""
    print("\n" + "="*60)
    print("Loading data...")
    print("="*60)


    past_emb_file = os.path.join(EMBEDDING_DIR, "all_past_embeddings.npz")
    print(f"[1/3] Loading embeddings from: {past_emb_file}")
    past_data = np.load(past_emb_file)
    embeddings = past_data['embeddings']  # (N, 1920)
    ids = past_data['ids']
    print(f"  Loaded {len(ids)} embeddings")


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
        df['year'] = df['Collection_Date'].apply(extract_year)

    print(f"  Loaded {len(df)} records")
    print(f"  Positive (Human): {df['label'].sum()} ({df['label'].mean()*100:.2f}%)")


    print(f"[3/3] Matching IDs...")
    id_col = df.columns[0]
    id_to_label = dict(zip(df[id_col].astype(str), df['label']))
    id_to_year = dict(zip(df[id_col].astype(str), df['year']))

    labels = []
    years = []
    valid_indices = []

    for i, seq_id in enumerate(ids):
        seq_id_str = str(seq_id)
        label = id_to_label.get(seq_id_str) or id_to_label.get(seq_id_str.split('.')[0])
        year = id_to_year.get(seq_id_str) or id_to_year.get(seq_id_str.split('.')[0])

        if label is not None and year is not None:
            labels.append(label)
            years.append(year)
            valid_indices.append(i)

    embeddings = embeddings[valid_indices]
    labels = np.array(labels)
    years = np.array(years)

    print(f"  Matched {len(labels)} samples")


    train_mask = years <= TRAIN_YEAR_END
    val_mask = (years >= VAL_YEAR_START) & (years <= VAL_YEAR_END)
    test_mask = years > VAL_YEAR_END

    print(f"\n[SPLIT]")
    print(f"  Train (<=={TRAIN_YEAR_END}): {train_mask.sum()} (Human: {labels[train_mask].sum()})")
    print(f"  Val ({VAL_YEAR_START}-{VAL_YEAR_END}): {val_mask.sum()} (Human: {labels[val_mask].sum()})")
    print(f"  Test (>{VAL_YEAR_END}): {test_mask.sum()} (Human: {labels[test_mask].sum()})")

    return {
        'train': (embeddings[train_mask], labels[train_mask]),
        'val': (embeddings[val_mask], labels[val_mask]),
        'test': (embeddings[test_mask], labels[test_mask]),
    }


# Load SARS-CoV-2-related evaluation data.
def load_sars_data():
    """Load SARS-CoV-2-related evaluation data."""
    print("\n" + "="*60)
    print("Loading SARS-CoV-2 data...")
    print("="*60)

    sars_emb_file = os.path.join(EMBEDDING_DIR, "sarbecovirus_future/future_embeddings.npz")
    print(f"[1/2] Loading embeddings from: {sars_emb_file}")
    sars_data = np.load(sars_emb_file)
    embeddings = sars_data['embeddings']
    ids = sars_data['ids']
    print(f"  Loaded {len(ids)} embeddings")


    print(f"[2/2] Loading labels from: {SARS_META_PATH}")
    sars_meta = pd.read_csv(SARS_META_PATH, sep='\t', skiprows=4, encoding='latin-1')
    sars_meta = sars_meta.rename(columns={'Accession': 'ID', 'host_label': 'true_label'})
    id_to_label = dict(zip(sars_meta['ID'].astype(str), sars_meta['true_label']))

    labels = np.array([id_to_label.get(str(sid), id_to_label.get(str(sid).split('.')[0], 0)) for sid in ids])
    print(f"  SARS-CoV-2: {len(labels)} samples (Human: {labels.sum()})")

    return embeddings, labels, ids


# Train the model and return checkpoints, metrics, and predictions.
def train_model(model, train_loader, val_loader, device):
    """Train the model and return checkpoints, metrics, and predictions."""
    print("\n" + "="*60)
    print("Training...")
    print("="*60)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def lr_lambda(epoch):
        if epoch < 3:
            return (epoch + 1) / 3
        progress = (epoch - 3) / (EPOCHS - 3)
        return 0.1 ** progress

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float('inf')
    best_state, best_epoch = None, 0
    select_from_epoch = max(1, EPOCHS - STABLE_TAIL + 1)

    print(f"  Epochs: {EPOCHS} (full run, select best val_loss from epoch {select_from_epoch}+)")
    print(f"  Loss: nnPU_cc (sigmoid surrogate, prior={CLASS_PRIOR}, beta={NNPU_BETA})")

    for ep in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_samples = 0

        for emb, yb in train_loader:
            emb, yb = emb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(emb)
            loss = nnpu_probability_loss(logits, yb, CLASS_PRIOR, beta=NNPU_BETA)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_loss += loss.item() * emb.size(0)
            train_samples += emb.size(0)

        train_loss /= train_samples
        scheduler.step()

        model.eval()
        val_probs, val_labels = [], []
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for emb, yb in val_loader:
                emb, yb = emb.to(device), yb.to(device)
                logits = model(emb)
                val_probs.extend(torch.sigmoid(logits).cpu().numpy())
                val_labels.extend(yb.cpu().numpy())
                loss = nnpu_probability_loss(logits, yb, CLASS_PRIOR, beta=NNPU_BETA)
                val_loss += loss.item() * emb.size(0)
                val_n += emb.size(0)

        val_loss /= val_n
        val_auc = roc_auc_score(val_labels, val_probs)
        val_preds = (np.array(val_probs) >= 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)

        val_labels_arr = np.array(val_labels)
        labeled_pos_mask = (val_labels_arr == 1)
        recall_on_labeled = val_preds[labeled_pos_mask].mean() if labeled_pos_mask.sum() > 0 else 0.0
        pred_pos_rate = val_preds.mean() if len(val_preds) > 0 else 1e-8
        pu_metric = (recall_on_labeled ** 2) / max(pred_pos_rate, 1e-8)

        selected_tag = ""
        if ep >= select_from_epoch and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            selected_tag = " ★BEST"

        val_prob_arr = np.array(val_probs)
        pred_pos_ratio = (val_prob_arr >= 0.5).mean()
        print(f"  Epoch {ep:3d} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}{selected_tag}")
        print(f"            | PU_metric={pu_metric:.4f} | val_pred_pos={pred_pos_ratio:.1%} | val_prob_mean={val_prob_arr.mean():.3f}")

    if best_state:
        model.load_state_dict(best_state)
        print(f"\n[TRAIN] Using best val_loss model: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
    else:
        print(f"\n[TRAIN] WARNING: No model selected from stable region, using last epoch")
    return model


# Evaluate predictions or a model on the provided dataset.
def evaluate(model, data_loader, device, name="Test"):
    """Evaluate predictions or a model on the provided dataset."""
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for emb, yb in data_loader:
            logits = model(emb.to(device))
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(yb.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    auc = roc_auc_score(all_labels, all_probs)
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_labels, preds)
    prec = precision_score(all_labels, preds, zero_division=0)
    rec = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)

    print(f"\n[{name} Results]")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")

    return {
        'auc': auc,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'probs': all_probs,
        'labels': all_labels,
    }


# Run the script workflow from data loading through output generation.
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")


    data = load_data()
    X_train, y_train = data['train']
    X_val, y_val = data['val']
    X_test, y_test = data['test']


    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float()),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float()),
        batch_size=BATCH_SIZE
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).float()),
        batch_size=BATCH_SIZE
    )


    model = EmbeddingClassifier(d_in=HIDDEN_DIM, verbose=True).to(device)
    model = train_model(model, train_loader, val_loader, device)


    print("\n" + "="*60)
    print("Evaluating on Past Data")
    print("="*60)

    train_results = evaluate(model, train_loader, device, "Train")
    val_results = evaluate(model, val_loader, device, "Val")
    test_results = evaluate(model, test_loader, device, "Test")


    print("\n" + "="*60)
    print("Evaluating on SARS-CoV-2")
    print("="*60)

    sars_emb, sars_labels, sars_ids = load_sars_data()
    model.eval()
    with torch.no_grad():
        sars_logits = model(torch.from_numpy(sars_emb).float().to(device))
        sars_probs = torch.sigmoid(sars_logits).cpu().numpy()

    sars_auc = roc_auc_score(sars_labels, sars_probs)
    human_prob = sars_probs[sars_labels == 1].mean() if (sars_labels == 1).sum() > 0 else 0
    non_human_prob = sars_probs[sars_labels == 0].mean() if (sars_labels == 0).sum() > 0 else 0
    sars_gap = human_prob - non_human_prob

    sars_preds = (sars_probs >= 0.5).astype(int)
    sars_acc = accuracy_score(sars_labels, sars_preds)
    sars_prec = precision_score(sars_labels, sars_preds, zero_division=0)
    sars_rec = recall_score(sars_labels, sars_preds, zero_division=0)
    sars_f1 = f1_score(sars_labels, sars_preds, zero_division=0)

    print(f"\n[SARS Results]")
    print(f"  AUC:       {sars_auc:.4f}")
    print(f"  Gap:       {sars_gap:.4f} (Human: {human_prob:.4f}, Non-Human: {non_human_prob:.4f})")
    print(f"  Accuracy:  {sars_acc:.4f}")
    print(f"  Precision: {sars_prec:.4f}")
    print(f"  Recall:    {sars_rec:.4f}")
    print(f"  F1:        {sars_f1:.4f}")


    results_summary = pd.DataFrame([
        {'Split': 'Train', 'AUC': train_results['auc'], 'F1': train_results['f1']},
        {'Split': 'Val', 'AUC': val_results['auc'], 'F1': val_results['f1']},
        {'Split': 'Test', 'AUC': test_results['auc'], 'F1': test_results['f1']},
        {'Split': 'SARS-CoV-2', 'AUC': sars_auc, 'F1': sars_f1, 'Gap': sars_gap},
    ])
    results_summary.to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)
    print(f"\n[SAVE] Results saved to: {OUTPUT_DIR}/results.csv")


    sars_df = pd.DataFrame({
        'ID': sars_ids,
        'true_label': sars_labels,
        'pred_label': sars_preds,
        'prob_human': sars_probs,
    })
    sars_df.to_csv(os.path.join(OUTPUT_DIR, "sars_predictions.csv"), index=False)
    print(f"[SAVE] SARS predictions saved to: {OUTPUT_DIR}/sars_predictions.csv")


    torch.save({
        'model_state_dict': model.state_dict(),
        'd_in': HIDDEN_DIM,
    }, os.path.join(OUTPUT_DIR, "model.pt"))
    print(f"[SAVE] Model saved to: {OUTPUT_DIR}/model.pt")

    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()

