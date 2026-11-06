# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the embedding-only ablation model on future datasets."""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load the embedding-only checkpoint and future embedding arrays.
# 2. Align future metadata labels by sequence ID.
# 3. Export subset metrics and prediction tables.


os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score

from evhost.models import EmbeddingClassifier


EMBEDDING_DIR = os.path.join(CONFIG["data_root"], "embeddings")
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
INFLUENZA_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")
SARS_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")

FUTURE_EMB_PATH = os.path.join(EMBEDDING_DIR, "all_future_embeddings_with_special.npz")
MODEL_PATH = os.path.join(CONFIG["output_root"], "results_embedding_only/model.pt")
OUTPUT_DIR = os.path.join(CONFIG["output_root"], "results_embedding_only/future_evaluation")

# Feature and model dimensions. These values must match the generated caches and checkpoints.
HIDDEN_DIM = 1920


# Load a trained model checkpoint.
def load_model(model_path, device):
    """Load a trained model checkpoint."""
    print(f"\n[LOAD MODEL] Loading from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)

    d_in = checkpoint.get('d_in', HIDDEN_DIM)
    model = EmbeddingClassifier(d_in=d_in).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"  Model loaded successfully (d_in={d_in})")
    return model


# Load all future data.
def load_all_future_data():
    """Load all future data."""
    print("\n" + "="*60)
    print("Loading All Future Data")
    print("="*60)


    print(f"[1/4] Loading embeddings from: {FUTURE_EMB_PATH}")
    future_data = np.load(FUTURE_EMB_PATH)
    embeddings = future_data['embeddings']
    ids = future_data['ids']
    print(f"  Loaded {len(ids)} embeddings")


    print(f"[2/4] Loading Table 2 (General future): {DATA_PATH}")
    metadata = pd.read_csv(DATA_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    metadata = metadata.rename(columns={metadata.columns[0]: 'ID'})

    if 'dataset' in metadata.columns:
        metadata_future = metadata[metadata['dataset'] == 'future'].copy()
    else:
        metadata_future = pd.DataFrame()
    print(f"  Table 2 future samples: {len(metadata_future)}")


    print(f"[3/4] Loading Table 3 (Influenza): {INFLUENZA_META_PATH}")
    influenza_meta = pd.read_csv(INFLUENZA_META_PATH, sep='\t', skiprows=4, encoding='latin-1')
    influenza_meta = influenza_meta.rename(columns={'Accession': 'ID', 'host': 'Host', 'label': 'host_label'})
    print(f"  Table 3 (Influenza) samples: {len(influenza_meta)}")


    print(f"[4/4] Loading Table 4 (SARS-CoV-2): {SARS_META_PATH}")
    sars_meta = pd.read_csv(SARS_META_PATH, sep='\t', skiprows=4, encoding='latin-1')
    sars_meta = sars_meta.rename(columns={'Accession': 'ID'})
    print(f"  Table 4 (SARS-CoV-2) samples: {len(sars_meta)}")


    print("\n[MAPPING] Building unified ID-to-label mapping...")
    id_to_host = {}
    id_to_label = {}
    id_to_source = {}

    # From Table 2 (General future)
    for _, row in metadata_future.iterrows():
        seq_id = str(row['ID'])
        host = str(row['Host']).lower() if pd.notna(row['Host']) else ''
        id_to_host[seq_id] = host
        id_to_host[seq_id.split('.')[0]] = host
        is_human = 'human' in host or 'homo sapiens' in host
        id_to_label[seq_id] = 1 if is_human else 0
        id_to_label[seq_id.split('.')[0]] = 1 if is_human else 0
        id_to_source[seq_id] = 'Other'
        id_to_source[seq_id.split('.')[0]] = 'Other'

    # From Table 3 (Influenza)
    for _, row in influenza_meta.iterrows():
        seq_id = str(row['ID'])
        host = str(row['Host']).lower() if pd.notna(row['Host']) else ''
        id_to_host[seq_id] = host
        id_to_host[seq_id.split('.')[0]] = host
        label = int(row['host_label']) if pd.notna(row['host_label']) else 0
        id_to_label[seq_id] = label
        id_to_label[seq_id.split('.')[0]] = label
        id_to_source[seq_id] = 'Influenza'
        id_to_source[seq_id.split('.')[0]] = 'Influenza'

    # From Table 4 (SARS-CoV-2)
    for _, row in sars_meta.iterrows():
        seq_id = str(row['ID'])
        host = str(row['Host']).lower() if pd.notna(row['Host']) else ''
        id_to_host[seq_id] = host
        id_to_host[seq_id.split('.')[0]] = host
        label = int(row['host_label']) if pd.notna(row['host_label']) else 0
        id_to_label[seq_id] = label
        id_to_label[seq_id.split('.')[0]] = label
        id_to_source[seq_id] = 'SARS-CoV-2'
        id_to_source[seq_id.split('.')[0]] = 'SARS-CoV-2'

    print(f"  Total host mappings: {len(id_to_host)}")


    print("\n[MATCHING] Matching embedding IDs to labels...")
    labels = []
    hosts = []
    sources = []

    for seq_id in ids:
        seq_id_str = str(seq_id)


        host = id_to_host.get(seq_id_str, '')
        if not host:
            host = id_to_host.get(seq_id_str.split('.')[0], '')


        label = id_to_label.get(seq_id_str, None)
        if label is None:
            label = id_to_label.get(seq_id_str.split('.')[0], None)


        if label is None:
            is_human = 'human' in host or 'homo sapiens' in host
            label = 1 if is_human else 0


        source = id_to_source.get(seq_id_str, '')
        if not source:
            source = id_to_source.get(seq_id_str.split('.')[0], 'Unknown')

        labels.append(label)
        hosts.append(host if host and host != 'nan' else 'Unknown')
        sources.append(source)

    labels = np.array(labels)
    sources = np.array(sources)

    print(f"  Matched {len(labels)} samples")
    print(f"  Human: {labels.sum()}, Non-Human: {(1-labels).sum()}")
    print(f"\n[SOURCE BREAKDOWN]")
    print(f"  SARS-CoV-2: {(sources == 'SARS-CoV-2').sum()}")
    print(f"  Influenza: {(sources == 'Influenza').sum()}")
    print(f"  Other: {(sources == 'Other').sum()}")
    print(f"  Unknown: {(sources == 'Unknown').sum()}")

    return embeddings, labels, sources, ids, hosts


# Evaluate subset.
def evaluate_subset(model, embeddings, labels, ids, hosts, device, name="Subset"):
    """Evaluate subset."""
    model.eval()
    all_probs = []

    with torch.no_grad():

        batch_size = 64
        for i in range(0, len(embeddings), batch_size):
            batch_emb = torch.from_numpy(embeddings[i:i+batch_size]).float().to(device)
            logits = model(batch_emb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)

    all_probs = np.array(all_probs)


    auc = roc_auc_score(labels, all_probs)
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)

    # Gap metric
    human_prob = all_probs[labels == 1].mean() if (labels == 1).sum() > 0 else 0
    non_human_prob = all_probs[labels == 0].mean() if (labels == 0).sum() > 0 else 0
    gap = human_prob - non_human_prob

    print(f"\n[{name}]")
    print(f"  Total samples: {len(labels)}")
    print(f"  Human: {labels.sum()}, Non-Human: {(1-labels).sum()}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Gap:       {gap:.4f} (Human: {human_prob:.4f}, Non-Human: {non_human_prob:.4f})")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")

    return {
        'name': name,
        'n_samples': len(labels),
        'n_human': int(labels.sum()),
        'n_non_human': int((1-labels).sum()),
        'auc': auc,
        'gap': gap,
        'human_prob': human_prob,
        'non_human_prob': non_human_prob,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'probs': all_probs,
        'preds': preds,
    }


# Run the script workflow from data loading through output generation.
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")


    model = load_model(MODEL_PATH, device)


    embeddings, labels, sources, ids, hosts = load_all_future_data()


    print("\n" + "="*60)
    print("Evaluating All Future Data")
    print("="*60)

    all_results = evaluate_subset(model, embeddings, labels, ids, hosts, device, "All Future Data")


    print("\n" + "="*60)
    print("Evaluating Subsets")
    print("="*60)

    results_list = [all_results]

    # SARS-CoV-2
    sars_mask = sources == 'SARS-CoV-2'
    if sars_mask.sum() > 0:
        sars_results = evaluate_subset(
            model, embeddings[sars_mask], labels[sars_mask],
            ids[sars_mask], [hosts[i] for i in range(len(hosts)) if sars_mask[i]],
            device, "SARS-CoV-2"
        )
        results_list.append(sars_results)

    # Influenza
    inf_mask = sources == 'Influenza'
    if inf_mask.sum() > 0:
        inf_results = evaluate_subset(
            model, embeddings[inf_mask], labels[inf_mask],
            ids[inf_mask], [hosts[i] for i in range(len(hosts)) if inf_mask[i]],
            device, "Influenza"
        )
        results_list.append(inf_results)

    # Other
    other_mask = sources == 'Other'
    if other_mask.sum() > 0:
        other_results = evaluate_subset(
            model, embeddings[other_mask], labels[other_mask],
            ids[other_mask], [hosts[i] for i in range(len(hosts)) if other_mask[i]],
            device, "Other Future"
        )
        results_list.append(other_results)


    print("\n" + "="*60)
    print("Saving Results")
    print("="*60)


    summary_df = pd.DataFrame([{
        'Subset': r['name'],
        'N_Samples': r['n_samples'],
        'N_Human': r['n_human'],
        'N_Non_Human': r['n_non_human'],
        'AUC': r['auc'],
        'Gap': r['gap'],
        'Human_Prob': r['human_prob'],
        'Non_Human_Prob': r['non_human_prob'],
        'Accuracy': r['accuracy'],
        'Precision': r['precision'],
        'Recall': r['recall'],
        'F1': r['f1'],
    } for r in results_list])

    summary_path = os.path.join(OUTPUT_DIR, "summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"[SAVE] Summary saved to: {summary_path}")


    predictions_df = pd.DataFrame({
        'ID': ids,
        'Host': hosts,
        'Source': sources,
        'true_label': labels,
        'pred_label': all_results['preds'],
        'prob_human': all_results['probs'],
    })

    predictions_path = os.path.join(OUTPUT_DIR, "all_future_predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)
    print(f"[SAVE] Predictions saved to: {predictions_path}")

    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()

