#!/usr/bin/env python3
"""
Simple example: Predict host for a single viral sequence.
Raw features are z-score normalized with the training-set statistics stored in
the checkpoint before inference.

Usage:
    python examples/simple_prediction.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import torch
from evhost.models import FusionClassifier
from evhost.utils import normalize_bio

NORM_STAT_KEYS = ("cpb_mean", "cpb_std", "non_cpb_mean", "non_cpb_std")


def load_model(model_path: Path, device: str = "cpu") -> tuple[FusionClassifier, dict]:
    """Load pre-trained EVHost model and its bio-feature normalization statistics."""
    # PyTorch checkpoints are executable serialization; only load trusted files.
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    missing_stats = [key for key in NORM_STAT_KEYS if key not in checkpoint]
    if missing_stats:
        raise KeyError(
            f"Checkpoint {model_path} does not contain the bio-feature "
            f"normalization statistics required for inference "
            f"(missing: {', '.join(missing_stats)})."
        )

    model = FusionClassifier(
        d_evo=checkpoint.get("d_evo", 1920),
        k_bio=checkpoint.get("k_bio", 211),
        d_bio=checkpoint.get("d_bio", 256),
        fusion_hidden=checkpoint.get("fusion_hidden", 512),
        evo_reduced_dim=checkpoint.get("evo_reduced_dim", 512),
        cpb_dim=checkpoint.get("cpb_dim", 256),
        cpb_compressed_dim=checkpoint.get("cpb_compressed_dim", 64),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, {key: checkpoint[key] for key in NORM_STAT_KEYS}


def load_test_data(data_dir: Path):
    """Load first test sequence's embedding and features."""
    emb_data = np.load(data_dir / "test_embeddings.npz")
    feat_data = dict(np.load(data_dir / "test_features.npz", allow_pickle=False))

    seq_id = str(emb_data["ids"][0])
    embedding = emb_data["embeddings"][0]

    cpb = feat_data["cpb"][0]
    non_cpb = np.concatenate([
        feat_data["cub"][0],
        feat_data["dinuc"][0],
        feat_data["aa_freq"][0],
        feat_data["bridge_dinuc"][0],
        feat_data["adaptation"][0],
        feat_data["zoonotic"][0],
    ])

    return seq_id, embedding, cpb, non_cpb


def main():
    print("=" * 60)
    print("EVHost Simple Prediction Example")
    print("=" * 60)

    # 1. Load model
    print("\n[1/3] Loading model...")
    model_path = Path(__file__).parent.parent / "models" / "evhost_best.pt"

    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Please run: bash models/download_models.sh")
        return

    model, norm_stats = load_model(model_path)
    print("Model loaded successfully")

    # 2. Load test data
    print("\n[2/3] Loading test sequence...")
    data_dir = Path(__file__).parent.parent / "data"
    seq_id, embedding, cpb, non_cpb = load_test_data(data_dir)
    print(f"Loaded sequence: {seq_id}")

    # z-score normalize raw bio features with the training-set statistics
    # stored in the checkpoint (same semantics as training and the official
    # prediction scripts).
    cpb = normalize_bio(cpb, norm_stats["cpb_mean"], norm_stats["cpb_std"])
    non_cpb = normalize_bio(non_cpb, norm_stats["non_cpb_mean"], norm_stats["non_cpb_std"])

    # 3. Predict
    print("\n[3/3] Making prediction...")
    with torch.no_grad():
        emb_t = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0)
        cpb_t = torch.tensor(cpb, dtype=torch.float32).unsqueeze(0)
        non_cpb_t = torch.tensor(non_cpb, dtype=torch.float32).unsqueeze(0)

        logit = model(emb_t, cpb_t, non_cpb_t)
        probability = torch.sigmoid(logit).item()

    predicted_host = "Human" if probability > 0.5 else "Non-Human"
    confidence = (
        "High" if probability > 0.8 or probability < 0.2 else
        "Medium" if probability > 0.65 or probability < 0.35 else
        "Low"
    )

    print("\n" + "=" * 60)
    print("Prediction Result")
    print("=" * 60)
    print(f"  Sequence ID:        {seq_id}")
    print(f"  Human Probability:  {probability:.4f}")
    print(f"  Predicted Host:     {predicted_host}")
    print(f"  Confidence:         {confidence}")
    print("=" * 60)

    print("\nInterpretation:")
    if probability > 0.8:
        print("  -> Strong evidence for human host")
    elif probability > 0.5:
        print("  -> Likely human host, but with some uncertainty")
    elif probability > 0.2:
        print("  -> Likely non-human host, but with some uncertainty")
    else:
        print("  -> Strong evidence for non-human host")


if __name__ == "__main__":
    main()

