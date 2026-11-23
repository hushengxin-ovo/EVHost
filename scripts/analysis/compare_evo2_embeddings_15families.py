#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Compare clustering behavior for fine-tuned and baseline Evo2 embeddings.
Figures generated:
  - side_by_side_scatter_comparison.png/.pdf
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
# 1. Load fine-tuned and baseline Evo2 embeddings for selected families.
# 2. Downsample representatives and run PCA/t-SNE clustering analyses.
# 3. Save clustering metrics and comparison plots.


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, confusion_matrix
from Bio import SeqIO
from tqdm import tqdm

from evhost.plotting import (
    figure_size_from_cm_raw,
    save_plot_with_pdf,
    setup_publication_style,
    get_style_constants,
    ACADEMIC_PALETTE,
)
import random
import json

setup_publication_style(base_font_size=6)
style_constants = get_style_constants()


# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
FINETUNED_EMB_DIR = os.path.join(CONFIG["data_root"], "embeddings")


OFFICIAL_EMB_DIR = os.path.join(CONFIG["data_root"], "embeddings_official")


DATA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset")


OUTPUT_DIR = os.path.join(CONFIG["data_root"], "analyze_embedding/comparison_15families_repr")


EXCLUDE_FOLDERS = {"000_phylogentic_tree", "*", "influenza_virus_future"}
FUTURE_ONLY_FOLDERS = {"influenza_virus_future", "sarbecovirus_future"}


OFFICIAL_MODEL_NAME = "evo2_1b_base"
OFFICIAL_LAYER_NAME = "blocks.14.mlp.l3"
MAX_SEQ_LENGTH = 8192
POOLING = "mean"
DEVICE = "cuda:0"

# Sliding-window settings for sequences longer than one context window.
WINDOW_SIZE = 8192
WINDOW_OVERLAP = 1024
WINDOW_STRIDE = WINDOW_SIZE - WINDOW_OVERLAP


REDUCTION_METHOD = "tsne"
N_FAMILIES = 15
N_CLUSTERS = 15
# Training, splitting, and reproducibility settings.
RANDOM_SEED = 42


USE_REPRESENTATIVE = True
MAX_REPR_PER_FAMILY = 50
MIN_REPR_PER_FAMILY = 10
# ========================================


def load_official_evo2_model(model_name: str = "evo2_1b_base", device: str = "cuda:0"):
    """Load official evo2 model."""
    from evo2 import Evo2

    print(f"[EVO2] Loading official model: {model_name}")
    evo2_model = Evo2(model_name=model_name)

    for param in evo2_model.model.parameters():
        param.requires_grad = False
    evo2_model.model.eval()

    print(f"[EVO2] Model loaded successfully")
    return evo2_model


# Read a FASTA file and return sequence ID and sequence pairs.
def read_fasta(fasta_path: str) -> List[Tuple[str, str]]:
    """Read a FASTA file and return sequence ID and sequence pairs."""
    sequences = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        sequences.append((record.id, str(record.seq)))
    return sequences


def _split_into_windows(seq: str, window_size: int, stride: int) -> List[str]:
    """Split a long sequence into overlapping windows."""
    n = len(seq)
    if n <= window_size:
        return [seq]
    chunks = []
    start = 0
    while start < n:
        end = min(start + window_size, n)
        chunks.append(seq[start:end])
        if end == n:
            break
        start += stride
    return chunks


@torch.no_grad()
def _embed_chunk_official(evo2_model, chunk_seq: str, layer_name: str, pooling: str,
                          device: str):
    """Embed one chunk with the official Evo2 model and pool it. Returns None on failure."""
    input_ids = torch.tensor(
        evo2_model.tokenizer.tokenize(chunk_seq),
        dtype=torch.int,
    ).unsqueeze(0).to(device)

    outputs, layer_embeddings = evo2_model(
        input_ids,
        return_embeddings=True,
        layer_names=[layer_name]
    )

    if layer_name not in layer_embeddings:
        return None
    emb = layer_embeddings[layer_name]

    if pooling == "last":
        emb_pooled = emb[:, -1, :]
    else:
        emb_pooled = emb.mean(dim=1)

    emb_np = emb_pooled.float().cpu().numpy().squeeze(0)
    if not np.isfinite(emb_np).all():
        return None
    return emb_np


# Extract embeddings official.
@torch.no_grad()
def extract_embeddings_official(
    evo2_model,
    sequences: List[Tuple[str, str]],
    layer_name: str = OFFICIAL_LAYER_NAME,
    pooling: str = POOLING,
    device: str = DEVICE,
    window_size: int = WINDOW_SIZE,
    window_overlap: int = WINDOW_OVERLAP,
) -> Tuple[np.ndarray, List[str]]:
    """Extract embeddings with the official Evo2 model.

    Sequences longer than window_size are split into overlapping windows
    (window_overlap nt); window-level embeddings are averaged with equal weight.
    """
    stride = window_size - window_overlap
    embeddings = []
    ids = []

    for seq_id, seq in tqdm(sequences, desc="Extracting official embeddings"):
        try:
            processed_seq = seq.upper().replace("U", "T")
            valid_chars = set('ACGTN')
            processed_seq = ''.join(c if c in valid_chars else 'N' for c in processed_seq)

            if len(processed_seq) < 4:
                continue

            if len(processed_seq) <= window_size:
                emb_np = _embed_chunk_official(evo2_model, processed_seq, layer_name,
                                               pooling, device)
                if emb_np is not None:
                    embeddings.append(emb_np)
                    ids.append(seq_id)
                continue

            # Long sequences: sliding windows with equal-weight averaging.
            chunk_embs = []
            for chunk in _split_into_windows(processed_seq, window_size, stride):
                if len(chunk) < 4:
                    continue
                emb_np = _embed_chunk_official(evo2_model, chunk, layer_name, pooling,
                                               device)
                if emb_np is not None:
                    chunk_embs.append(emb_np)
            if chunk_embs:
                merged = np.mean(np.stack(chunk_embs, axis=0), axis=0)
                embeddings.append(merged.astype(np.float32))
                ids.append(seq_id)

        except Exception as e:
            print(f"[ERROR] {seq_id}: {e}")
            continue

    if not embeddings:
        return np.empty((0,)), []

    return np.vstack(embeddings), ids


# Load finetuned embeddings.
def load_finetuned_embeddings(family_folders: List[str]) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Load finetuned embeddings."""
    embeddings_dict = {}

    for folder_name in family_folders:
        folder_path = Path(FINETUNED_EMB_DIR) / folder_name


        all_emb = []
        all_ids = []

        past_file = folder_path / "past_embeddings.npz"
        if past_file.exists():
            data = np.load(str(past_file))
            all_emb.append(data['embeddings'])
            all_ids.extend(data['ids'].tolist())

        future_file = folder_path / "future_embeddings.npz"
        if future_file.exists():
            data = np.load(str(future_file))
            all_emb.append(data['embeddings'])
            all_ids.extend(data['ids'].tolist())

        if all_emb:
            embeddings_dict[folder_name] = (np.vstack(all_emb), all_ids)
            print(f"[LOAD] {folder_name}: {len(all_ids)} sequences")

    return embeddings_dict


# Load official embeddings cached.
def load_official_embeddings_cached(family_folders: List[str]) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Load official embeddings cached."""
    embeddings_dict = {}
    missing = []

    for folder_name in family_folders:
        folder_path = Path(OFFICIAL_EMB_DIR) / folder_name
        all_emb = []
        all_ids = []

        past_file = folder_path / "past_embeddings.npz"
        if past_file.exists():
            data = np.load(str(past_file))
            all_emb.append(data['embeddings'])
            all_ids.extend(data['ids'].tolist())

        future_file = folder_path / "future_embeddings.npz"
        if future_file.exists():
            data = np.load(str(future_file))
            all_emb.append(data['embeddings'])
            all_ids.extend(data['ids'].tolist())

        if all_emb:
            embeddings_dict[folder_name] = (np.vstack(all_emb), all_ids)
            print(f"[CACHE] {folder_name}: {len(all_ids)} sequences")
        else:
            missing.append(folder_name)

    if missing:
        print(f"[CACHE] Missing official embeddings for {len(missing)} families: {missing}")
        return None

    return embeddings_dict


# Save official embeddings.
def save_official_embeddings(
    family_name: str,
    embeddings: np.ndarray,
    ids: List[str],
    is_past: bool,
):
    """Save official embeddings."""
    folder_path = Path(OFFICIAL_EMB_DIR) / family_name
    os.makedirs(str(folder_path), exist_ok=True)

    filename = "past_embeddings.npz" if is_past else "future_embeddings.npz"
    output_path = folder_path / filename
    np.savez(str(output_path), embeddings=embeddings, ids=np.array(ids))
    print(f"[SAVE] {output_path} ({len(ids)} sequences)")


# Load sequences for families.
def load_sequences_for_families(family_folders: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    """Load sequences for families."""
    sequences_dict = {}

    for folder_name in family_folders:
        folder_path = Path(DATA_DIR) / folder_name
        all_seqs = []

        is_future_only = folder_name in FUTURE_ONLY_FOLDERS


        if not is_future_only:
            past_file = folder_path / "past.fasta"
            if past_file.exists():
                all_seqs.extend(read_fasta(str(past_file)))


        future_file = folder_path / "future.fasta"

        if folder_name == "influenza_virus_future":
            future_file = folder_path / "influenza_virus" / "future.fasta"
        elif folder_name == "sarbecovirus_future":
            future_file = folder_path / "sarbecovirus" / "future.fasta"

        if future_file.exists():
            all_seqs.extend(read_fasta(str(future_file)))

        if all_seqs:
            sequences_dict[folder_name] = all_seqs
            print(f"[LOAD] {folder_name}: {len(all_seqs)} sequences")

    return sequences_dict


# Select representative sequences.
def select_representative_sequences(
    emb_dict: Dict[str, Tuple[np.ndarray, List[str]]],
    max_per_family: int = MAX_REPR_PER_FAMILY,
    min_per_family: int = MIN_REPR_PER_FAMILY,
) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Select representative sequences."""
    result = {}

    for family, (emb, ids) in emb_dict.items():
        n_seqs = emb.shape[0]

        if n_seqs <= min_per_family:

            result[family] = (emb, ids)
            print(f"[REPR] {family}: {n_seqs} seqs (all kept, below minimum)")
            continue


        n_repr = min(max_per_family, n_seqs)
        n_repr = max(n_repr, min_per_family)


        scaler = StandardScaler()
        emb_scaled = scaler.fit_transform(emb)

        kmeans = KMeans(n_clusters=n_repr, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(emb_scaled)


        selected_indices = []
        for c in range(n_repr):
            mask = cluster_labels == c
            if not mask.any():
                continue
            cluster_emb = emb_scaled[mask]
            cluster_indices = np.where(mask)[0]
            center = kmeans.cluster_centers_[c]
            distances = np.linalg.norm(cluster_emb - center, axis=1)
            best_idx = cluster_indices[np.argmin(distances)]
            selected_indices.append(best_idx)

        selected_indices = sorted(selected_indices)
        result[family] = (emb[selected_indices], [ids[i] for i in selected_indices])
        print(f"[REPR] {family}: {n_seqs} -> {len(selected_indices)} representative seqs")

    return result


# Perform dimensionality reduction.
def perform_dimensionality_reduction(
    embeddings: np.ndarray,
    method: str = "umap",
    n_components: int = 2,
    pca_first: int = 50,
) -> np.ndarray:
    """Perform dimensionality reduction."""
    print(f"[REDUCE] method={method}, input_shape={embeddings.shape}")

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(embeddings)


    if emb_scaled.shape[1] > pca_first:
        print(f"[REDUCE] Pre-reducing with PCA: {emb_scaled.shape[1]} -> {pca_first}")
        pca = PCA(n_components=pca_first, random_state=42)
        emb_scaled = pca.fit_transform(emb_scaled)

    if method.lower() == "tsne":
        perplexity = min(30, max(5, emb_scaled.shape[0] // 2))
        print(f"[REDUCE] Running t-SNE with perplexity={perplexity}")

        reducer = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=42,
            n_jobs=4,
        )
    else:
        reducer = PCA(n_components=n_components, random_state=42)

    reduced = reducer.fit_transform(emb_scaled)
    print(f"[REDUCE] Output shape: {reduced.shape}")
    return reduced


#  family palette step used by this workflow.
def _family_palette(labels: List[str]):
    unique_labels = list(labels)
    repeats = (len(unique_labels) // len(ACADEMIC_PALETTE)) + 1
    color_list = (ACADEMIC_PALETTE * repeats)[:len(unique_labels)]
    return {label: color_list[idx] for idx, label in enumerate(unique_labels)}


#  shorten family name step used by this workflow.
def _shorten_family_name(name: str, max_len: int = 22) -> str:
    short = name.replace("_virus", "").replace("_", " ")
    if len(short) > max_len:
        return short[: max_len - 1] + "."
    return short


# Evaluate clustering.
def evaluate_clustering(
    embeddings_2d: np.ndarray,
    true_labels: List[str],
    n_clusters: int = 15,
) -> tuple:
    """Evaluate clustering."""
    print(f"[CLUSTER] K-means clustering with k={n_clusters}")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    pred_labels = kmeans.fit_predict(embeddings_2d)

    metrics = calculate_clustering_metrics(true_labels, pred_labels, embeddings_2d)

    return pred_labels, metrics


# Calculate clustering metrics.
def calculate_clustering_metrics(
    true_labels: List[str],
    pred_labels: np.ndarray,
    embeddings_2d: np.ndarray,
) -> dict:
    """Calculate clustering metrics."""
    unique_labels = list(set(true_labels))
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    true_labels_numeric = np.array([label_to_id[label] for label in true_labels])

    ari = adjusted_rand_score(true_labels_numeric, pred_labels)
    nmi = normalized_mutual_info_score(true_labels_numeric, pred_labels)

    n_clusters = len(set(pred_labels)) - (1 if -1 in pred_labels else 0)
    if n_clusters > 1:
        silhouette = silhouette_score(embeddings_2d, pred_labels)
    else:
        silhouette = -1.0

    metrics = {
        'adjusted_rand_index': float(ari),
        'normalized_mutual_info': float(nmi),
        'silhouette_score': float(silhouette),
        'n_true_classes': len(unique_labels),
        'n_predicted_clusters': n_clusters,
    }

    return metrics


# Plot side by side scatter step used by this workflow.
def plot_side_by_side_scatter(
    finetuned_2d: np.ndarray,
    finetuned_labels: List[str],
    official_2d: np.ndarray,
    official_labels: List[str],
    finetuned_metrics: dict,
    official_metrics: dict,
    output_path: str,
):
    all_families = sorted(set(finetuned_labels) | set(official_labels))
    palette = _family_palette(all_families)
    short_names = {fam: _shorten_family_name(fam) for fam in all_families}
    fig = plt.figure(figsize=figure_size_from_cm_raw(13.6, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.42], hspace=0.10, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    for ax, emb_2d, labels, metrics, title_prefix in [
        (ax1, finetuned_2d, finetuned_labels, finetuned_metrics, "Finetuned Evo2"),
        (ax2, official_2d, official_labels, official_metrics, "Official Evo2"),
    ]:
        df = pd.DataFrame({"t-SNE 1": emb_2d[:, 0], "t-SNE 2": emb_2d[:, 1], "Family": [short_names[l] for l in labels]})
        sns.scatterplot(
            data=df,
            x="t-SNE 1",
            y="t-SNE 2",
            hue="Family",
            hue_order=[short_names[f] for f in all_families],
            palette={short_names[f]: palette[f] for f in all_families},
            s=18,
            alpha=0.82,
            edgecolor="none",
            linewidth=0.0,
            ax=ax,
        )
        ax.text(
            0.02,
            0.98,
            f"{title_prefix}\nARI={metrics['adjusted_rand_index']:.3f}   "
            f"NMI={metrics['normalized_mutual_info']:.3f}   "
            f"Sil={metrics['silhouette_score']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=style_constants['LEGEND_FONT_SIZE'],
            color=style_constants['TEXT_COLOR'],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        )
        ax.set_xlabel("t-SNE 1", fontsize=style_constants['TICK_FONT_SIZE'] + 1)
        ax.set_ylabel("t-SNE 2", fontsize=style_constants['TICK_FONT_SIZE'] + 1)
        legend = ax.get_legend()
        if legend:
            legend.remove()
        ax.grid(True, alpha=0.15, linestyle="--", linewidth=0.5, color=style_constants['TEXT_COLOR'])
        ax.set_axisbelow(True)
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(style_constants['TEXT_COLOR'])
        ax.spines["bottom"].set_color(style_constants['TEXT_COLOR'])
        ax.spines["left"].set_linewidth(style_constants['AXIS_LINEWIDTH'])
        ax.spines["bottom"].set_linewidth(style_constants['AXIS_LINEWIDTH'])
        ax.tick_params(axis="both", which="major", width=style_constants['MAJOR_TICK_WIDTH'], length=style_constants['MAJOR_TICK_LENGTH'], colors=style_constants['TEXT_COLOR'])
        ax.tick_params(axis="both", which="minor", width=style_constants['MINOR_TICK_WIDTH'], length=style_constants['MINOR_TICK_LENGTH'], colors=style_constants['TEXT_COLOR'])

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[fam], markersize=6, label=short_names[fam], markeredgecolor="none")
        for fam in all_families
    ]
    legend_ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=min(3, len(all_families)),
        fontsize=style_constants['LEGEND_FONT_SIZE'],
        frameon=False,
        columnspacing=0.85,
        handletextpad=0.4,
        labelspacing=0.45,
    )
    fig.subplots_adjust(left=0.10, right=0.995, top=0.96, bottom=0.08)
    save_plot_with_pdf(output_path, fig=fig, facecolor="white")
    plt.close(fig)


# Run the script workflow from data loading through output generation.
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)


    data_path = Path(DATA_DIR)
    all_folders = [f.name for f in data_path.iterdir()
                   if f.is_dir() and f.name not in EXCLUDE_FOLDERS]
    all_folders = sorted(all_folders)

    print(f"[INFO] Total available families: {len(all_folders)}")


    selected_families = random.sample(all_folders, min(N_FAMILIES, len(all_folders)))
    selected_families = sorted(selected_families)

    print(f"\n[INFO] Selected {len(selected_families)} families:")
    for i, family in enumerate(selected_families, 1):
        print(f"  {i}. {family}")


    with open(os.path.join(OUTPUT_DIR, "selected_families.txt"), "w") as f:
        f.write("\n".join(selected_families))


    print(f"\n{'='*60}")
    print("Loading finetuned model embeddings...")
    print("=" * 60)

    finetuned_emb_dict = load_finetuned_embeddings(selected_families)


    if USE_REPRESENTATIVE:
        print(f"\n{'='*60}")
        print("Selecting representative sequences for finetuned model...")
        print("=" * 60)
        finetuned_emb_dict = select_representative_sequences(finetuned_emb_dict)


    finetuned_all_emb = []
    finetuned_all_labels = []

    for family, (emb, ids) in finetuned_emb_dict.items():
        finetuned_all_emb.append(emb)
        finetuned_all_labels.extend([family] * len(ids))

    finetuned_embeddings = np.vstack(finetuned_all_emb)
    print(f"[INFO] Finetuned embeddings shape: {finetuned_embeddings.shape}")


    print(f"\n{'='*60}")
    print("Dimensionality reduction for finetuned model...")
    print("=" * 60)

    finetuned_reduced = perform_dimensionality_reduction(
        finetuned_embeddings,
        method=REDUCTION_METHOD,
        n_components=2,
    )



    print(f"\n{'='*60}")
    print("Clustering evaluation for finetuned model...")
    print("=" * 60)

    finetuned_pred_labels, finetuned_metrics = evaluate_clustering(
        embeddings_2d=finetuned_reduced,
        true_labels=finetuned_all_labels,
        n_clusters=N_CLUSTERS,
    )

    print(f"\n[METRICS] Finetuned Model:")
    print(f"  True classes: {finetuned_metrics['n_true_classes']}")
    print(f"  Predicted clusters: {finetuned_metrics['n_predicted_clusters']}")
    print(f"  ARI: {finetuned_metrics['adjusted_rand_index']:.3f}")
    print(f"  NMI: {finetuned_metrics['normalized_mutual_info']:.3f}")
    print(f"  Silhouette: {finetuned_metrics['silhouette_score']:.3f}")





    print(f"\n{'='*60}")
    print("Loading official model embeddings...")
    print("=" * 60)

    official_emb_dict = load_official_embeddings_cached(selected_families)

    if official_emb_dict is not None:

        print("[INFO] Official embeddings loaded from cache")
    else:

        print("[INFO] Cache incomplete, extracting official embeddings from model...")

        evo2_model = load_official_evo2_model(OFFICIAL_MODEL_NAME, DEVICE)
        sequences_dict = load_sequences_for_families(selected_families)
        official_emb_dict = {}

        for family in selected_families:
            if family not in sequences_dict:
                print(f"[WARN] No sequences found for {family}")
                continue

            print(f"\n[EXTRACT] {family}")
            sequences = sequences_dict[family]
            is_future_only = family in FUTURE_ONLY_FOLDERS


            folder_path = Path(DATA_DIR) / family

            past_emb_list, past_ids_list = [], []
            future_emb_list, future_ids_list = [], []

            # past sequences
            if not is_future_only:
                past_file = folder_path / "past.fasta"
                if past_file.exists():
                    past_seqs = read_fasta(str(past_file))
                    if past_seqs:
                        emb, ids = extract_embeddings_official(
                            evo2_model=evo2_model, sequences=past_seqs,
                            layer_name=OFFICIAL_LAYER_NAME,
                            pooling=POOLING, device=DEVICE,
                        )
                        if emb.size > 0:
                            save_official_embeddings(family, emb, ids, is_past=True)
                            past_emb_list.append(emb)
                            past_ids_list.extend(ids)

            # future sequences
            future_file = folder_path / "future.fasta"
            if family == "influenza_virus_future":
                future_file = folder_path / "influenza_virus" / "future.fasta"
            elif family == "sarbecovirus_future":
                future_file = folder_path / "sarbecovirus" / "future.fasta"

            if future_file.exists():
                future_seqs = read_fasta(str(future_file))
                if future_seqs:
                    emb, ids = extract_embeddings_official(
                        evo2_model=evo2_model, sequences=future_seqs,
                        layer_name=OFFICIAL_LAYER_NAME,
                        pooling=POOLING, device=DEVICE,
                    )
                    if emb.size > 0:
                        save_official_embeddings(family, emb, ids, is_past=False)
                        future_emb_list.append(emb)
                        future_ids_list.extend(ids)

            all_emb = past_emb_list + future_emb_list
            all_ids = past_ids_list + future_ids_list
            if all_emb:
                official_emb_dict[family] = (np.vstack(all_emb), all_ids)
                print(f"  Total: {len(all_ids)} embeddings")

            torch.cuda.empty_cache()

        del evo2_model
        torch.cuda.empty_cache()



    if USE_REPRESENTATIVE:
        print(f"\n{'='*60}")
        print("Selecting representative sequences for official model...")
        print("=" * 60)
        official_emb_dict = select_representative_sequences(official_emb_dict)

    official_all_emb = []
    official_all_labels = []

    for family, (emb, ids) in official_emb_dict.items():
        official_all_emb.append(emb)
        official_all_labels.extend([family] * len(ids))

    if not official_all_emb:
        print("[ERROR] No official model embeddings available")
        return

    official_embeddings = np.vstack(official_all_emb)
    print(f"[INFO] Official embeddings shape: {official_embeddings.shape}")


    print(f"\n{'='*60}")
    print("Dimensionality reduction for official model...")
    print("=" * 60)

    official_reduced = perform_dimensionality_reduction(
        official_embeddings,
        method=REDUCTION_METHOD,
        n_components=2,
    )



    print(f"\n{'='*60}")
    print("Clustering evaluation for official model...")
    print("=" * 60)

    official_pred_labels, official_metrics = evaluate_clustering(
        embeddings_2d=official_reduced,
        true_labels=official_all_labels,
        n_clusters=N_CLUSTERS,
    )

    print(f"\n[METRICS] Official Model:")
    print(f"  True classes: {official_metrics['n_true_classes']}")
    print(f"  Predicted clusters: {official_metrics['n_predicted_clusters']}")
    print(f"  ARI: {official_metrics['adjusted_rand_index']:.3f}")
    print(f"  NMI: {official_metrics['normalized_mutual_info']:.3f}")
    print(f"  Silhouette: {official_metrics['silhouette_score']:.3f}")





    print(f"\n{'='*60}")
    print("Saving results...")
    print("=" * 60)

    np.savez(
        os.path.join(OUTPUT_DIR, "finetuned_results.npz"),
        embeddings=finetuned_embeddings,
        embeddings_2d=finetuned_reduced,
        labels=np.array(finetuned_all_labels),
        cluster_labels=finetuned_pred_labels,
    )

    np.savez(
        os.path.join(OUTPUT_DIR, "official_results.npz"),
        embeddings=official_embeddings,
        embeddings_2d=official_reduced,
        labels=np.array(official_all_labels),
        cluster_labels=official_pred_labels,
    )


    clustering_metrics = {
        'finetuned_model': finetuned_metrics,
        'official_model': official_metrics,
    }

    with open(os.path.join(OUTPUT_DIR, "clustering_metrics.json"), "w") as f:
        json.dump(clustering_metrics, f, indent=2)

    print(f"\n[DONE] All results saved to: {OUTPUT_DIR}")
    print(f"  - Finetuned: {len(finetuned_all_labels)} sequences")
    print(f"  - Official: {len(official_all_labels)} sequences")
    print(f"  - Clustering metrics saved to: clustering_metrics.json")


    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<30} {'Finetuned':<15} {'Official':<15}")
    print("-" * 60)
    print(f"{'Number of Clusters':<30} {N_CLUSTERS:<15} {N_CLUSTERS:<15}")
    print(f"{'Adjusted Rand Index':<30} {finetuned_metrics['adjusted_rand_index']:<15.3f} {official_metrics['adjusted_rand_index']:<15.3f}")
    print(f"{'Normalized Mutual Info':<30} {finetuned_metrics['normalized_mutual_info']:<15.3f} {official_metrics['normalized_mutual_info']:<15.3f}")
    print(f"{'Silhouette Score':<30} {finetuned_metrics['silhouette_score']:<15.3f} {official_metrics['silhouette_score']:<15.3f}")
    print("=" * 60)


    print(f"\n{'='*60}")
    print("Generating model comparison plots...")
    print("=" * 60)




    plot_side_by_side_scatter(
        finetuned_2d=finetuned_reduced,
        finetuned_labels=finetuned_all_labels,
        official_2d=official_reduced,
        official_labels=official_all_labels,
        finetuned_metrics=finetuned_metrics,
        official_metrics=official_metrics,
        output_path=os.path.join(OUTPUT_DIR, "side_by_side_scatter_comparison.png"),
    )


if __name__ == "__main__":
    main()

