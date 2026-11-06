"""Feature loading and normalization utilities."""

from __future__ import annotations

import os
import pickle

import numpy as np


CUB_DIM = 64
DINUC_DIM = 16
CPB_DIM = 256
AA_FREQ_DIM = 20
BRIDGE_DINUC_DIM = 16
ADAPTATION_DIM = 24
ZOONOTIC_DIM = 7


def load_bio_features_by_ids(
    cache_path: str,
    seq_ids: list[str],
    verbose: bool = True,
) -> dict:
    """Load genomic features from cache and match by sequence IDs."""
    n_samples = len(seq_ids)
    features = {
        "cub": np.zeros((n_samples, CUB_DIM), dtype=np.float32),
        "dinuc": np.zeros((n_samples, DINUC_DIM), dtype=np.float32),
        "cpb": np.zeros((n_samples, CPB_DIM), dtype=np.float32),
        "aa_freq": np.zeros((n_samples, AA_FREQ_DIM), dtype=np.float32),
        "bridge_dinuc": np.zeros((n_samples, BRIDGE_DINUC_DIM), dtype=np.float32),
        "adaptation": np.zeros((n_samples, ADAPTATION_DIM), dtype=np.float32),
        "zoonotic": np.zeros((n_samples, ZOONOTIC_DIM), dtype=np.float32),
    }

    if not os.path.exists(cache_path):
        if verbose:
            print(f"[FEATURES] Cache not found: {cache_path}")
        return features

    with open(cache_path, "rb") as f:
        cached = pickle.load(f)

    cached_ids = cached.get("ids", [])
    cached_id_to_idx = {}
    for i, sid in enumerate(cached_ids):
        sid_str = str(sid)
        cached_id_to_idx[sid_str] = i
        if "." in sid_str:
            cached_id_to_idx[sid_str.split(".")[0]] = i

    matched = 0
    for i, seq_id in enumerate(seq_ids):
        seq_id_str = str(seq_id)
        idx = cached_id_to_idx.get(seq_id_str)
        if idx is None and "." in seq_id_str:
            idx = cached_id_to_idx.get(seq_id_str.split(".")[0])
        if idx is not None:
            for key in features:
                if key in cached and idx < len(cached[key]):
                    features[key][i] = cached[key][idx]
            matched += 1

    if verbose:
        print(f"[FEATURES] Matched: {matched}/{n_samples} ({matched/n_samples*100:.1f}%)")

    return features


def concat_bio_features(features: dict) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate genomic features into CPB and non-CPB groups."""
    cpb = features["cpb"]
    non_cpb = np.concatenate(
        [
            features["cub"],
            features["dinuc"],
            features["aa_freq"],
            features["bridge_dinuc"],
            features["adaptation"],
            features["zoonotic"],
        ],
        axis=-1,
    )
    return cpb, non_cpb


def compute_bio_norm_params(bio_concat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalization parameters (mean and std) for genomic features."""
    mean = np.nanmean(bio_concat, axis=0)
    std = np.nanstd(bio_concat, axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def normalize_bio(
    bio_concat: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Normalize genomic features using training set statistics."""
    result = (bio_concat - mean) / std
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
