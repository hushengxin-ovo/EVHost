#!/usr/bin/env python3
"""
EVHost Host Prediction Script

Simple command-line interface for predicting viral hosts from FASTA sequences.
Raw features are z-score normalized with the training-set statistics stored in
the checkpoint before inference.

Usage:
    python scripts/predict_host.py --input sequences.fasta --embeddings your_embeddings.npz --features your_features.npz --output predictions.csv

Example:
    python scripts/predict_host.py \
        --input data/test_sequences.fasta \
        --embeddings data/test_embeddings.npz \
        --features data/test_features.npz \
        --model models/evhost_best.pt \
        --output predictions.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Add src to path
_PROJECT_ROOT = Path(__file__).parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from evhost.models import FusionClassifier
from evhost.utils import get_config, normalize_bio, read_fasta

# Default paths
CONFIG = get_config()
DEFAULT_MODEL = Path(CONFIG["model_root"]) / "evhost_best.pt"
DEFAULT_EMBEDDINGS = Path(CONFIG["data_root"]) / "test_embeddings.npz"
DEFAULT_FEATURES = Path(CONFIG["data_root"]) / "test_features.npz"


NORM_STAT_KEYS = ("cpb_mean", "cpb_std", "non_cpb_mean", "non_cpb_std")


def load_model(model_path: Path, device: str = "cpu") -> tuple[FusionClassifier, dict]:
    """Load pre-trained EVHost model and its bio-feature normalization statistics."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            f"Please download the model first:\n"
            f"  bash models/download_models.sh"
        )

    print(f"[MODEL] Loading from {model_path}")
    # PyTorch checkpoints are executable serialization; only load trusted files.
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    missing_stats = [key for key in NORM_STAT_KEYS if key not in checkpoint]
    if missing_stats:
        raise KeyError(
            f"Checkpoint {model_path} does not contain the bio-feature "
            f"normalization statistics required for inference "
            f"(missing: {', '.join(missing_stats)}). Raw features must be "
            f"z-score normalized with the training-set statistics; please use "
            f"a checkpoint saved by the EVHost training scripts."
        )
    norm_stats = {key: checkpoint[key] for key in NORM_STAT_KEYS}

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
    print(f"[MODEL] Loaded successfully")
    return model, norm_stats


def load_embeddings_and_features(
    sequence_ids: list[str],
    embeddings_path: Path,
    features_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load pre-computed embeddings and features for given sequence IDs."""
    

    # Load embeddings
    print(f"[DATA] Loading embeddings from {embeddings_path}")
    emb_data = np.load(embeddings_path)
    emb_ids = [str(x).strip() for x in emb_data["ids"]]
    embeddings = emb_data["embeddings"]

    # Load features
    print(f"[DATA] Loading features from {features_path}")
    feat_data = dict(np.load(features_path, allow_pickle=False))
    feat_ids = [str(x).strip() for x in feat_data["ids"]]

    # Match IDs (try exact match first, then base ID without version)
    id_to_emb_idx = {sid: i for i, sid in enumerate(emb_ids)}
    id_to_feat_idx = {sid: i for i, sid in enumerate(feat_ids)}

    # Also add base IDs (without version numbers)
    for i, sid in enumerate(emb_ids):
        base_id = sid.split('.')[0] if '.' in sid else sid
        if base_id not in id_to_emb_idx:
            id_to_emb_idx[base_id] = i

    for i, sid in enumerate(feat_ids):
        base_id = sid.split('.')[0] if '.' in sid else sid
        if base_id not in id_to_feat_idx:
            id_to_feat_idx[base_id] = i

    matched_embeddings = []
    matched_cpb = []
    matched_non_cpb = []
    matched_ids = []

    for seq_id in sequence_ids:
        seq_id_clean = str(seq_id).strip()
        base_id = seq_id_clean.split('.')[0] if '.' in seq_id_clean else seq_id_clean

        # Try exact match first, then base ID
        emb_idx = id_to_emb_idx.get(seq_id_clean)
        if emb_idx is None:
            emb_idx = id_to_emb_idx.get(base_id)
        feat_idx = id_to_feat_idx.get(seq_id_clean)
        if feat_idx is None:
            feat_idx = id_to_feat_idx.get(base_id)

        if emb_idx is not None and feat_idx is not None:
            matched_embeddings.append(embeddings[emb_idx])
            matched_cpb.append(feat_data["cpb"][feat_idx])

            # Concatenate non-CPB features
            non_cpb = np.concatenate([
                feat_data["cub"][feat_idx],
                feat_data["dinuc"][feat_idx],
                feat_data["aa_freq"][feat_idx],
                feat_data["bridge_dinuc"][feat_idx],
                feat_data["adaptation"][feat_idx],
                feat_data["zoonotic"][feat_idx],
            ])
            matched_non_cpb.append(non_cpb)
            matched_ids.append(seq_id_clean)

    if len(matched_ids) == 0:
        raise ValueError(
            f"No matching sequences found in embeddings/features.\n"
            f"  Sequences in FASTA: {len(sequence_ids)}\n"
            f"  Sequences in embeddings: {len(emb_ids)}\n"
            f"  Sequences in features: {len(feat_ids)}\n"
            f"Please ensure sequence IDs match between files."
        )

    print(f"[DATA] Matched {len(matched_ids)}/{len(sequence_ids)} sequences")

    return (
        np.array(matched_embeddings),
        np.array(matched_cpb),
        np.array(matched_non_cpb),
        matched_ids,
    )


@torch.no_grad()
def predict_batch(
    model: FusionClassifier,
    embeddings: np.ndarray,
    cpb_features: np.ndarray,
    non_cpb_features: np.ndarray,
    device: str = "cpu",
    batch_size: int = 32,
) -> np.ndarray:
    """Run batch prediction."""
    model.eval()

    n_samples = len(embeddings)
    all_probs = []

    for i in range(0, n_samples, batch_size):
        batch_emb = torch.from_numpy(embeddings[i:i+batch_size]).float().to(device)
        batch_cpb = torch.from_numpy(cpb_features[i:i+batch_size]).float().to(device)
        batch_non_cpb = torch.from_numpy(non_cpb_features[i:i+batch_size]).float().to(device)

        logits = model(batch_emb, batch_cpb, batch_non_cpb)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)

    return np.array(all_probs).flatten()


def classify_confidence(prob: float, threshold: float = 0.5) -> str:
    """Classify prediction confidence."""
    distance_from_threshold = abs(prob - threshold)
    if distance_from_threshold > 0.3:
        return "High"
    elif distance_from_threshold > 0.15:
        return "Medium"
    else:
        return "Low"


def main():
    parser = argparse.ArgumentParser(
        description="Predict viral hosts using EVHost",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict on the bundled test set
  python scripts/predict_host.py --input data/test_sequences.fasta --embeddings data/test_embeddings.npz --features data/test_features.npz --output predictions.csv

  # With custom embeddings/features and model
  python scripts/predict_host.py --input sequences.fasta --embeddings your_embeddings.npz --features your_features.npz --model models/custom.pt --output predictions.csv

  # Adjust threshold
  python scripts/predict_host.py --input sequences.fasta --embeddings your_embeddings.npz --features your_features.npz --threshold 0.6 --output predictions.csv
        """
    )

    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input FASTA file with viral sequences"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output CSV file for predictions"
    )
    parser.add_argument(
        "--model", "-m",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Path to model checkpoint (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_EMBEDDINGS,
        help="Path to pre-computed embeddings NPZ file"
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES,
        help="Path to pre-computed features NPZ file"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Classification threshold (default: 0.5)"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for prediction"
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Load sequences
    print(f"\n{'='*60}")
    print("EVHost: Viral Host Prediction")
    print(f"{'='*60}\n")

    print(f"[INPUT] Reading sequences from {args.input}")
    sequences = read_fasta(str(args.input))
    sequence_ids = list(sequences.keys())
    print(f"[INPUT] Found {len(sequence_ids)} sequences")

    # Load model
    model, norm_stats = load_model(args.model, args.device)

    # Load embeddings and features
    embeddings, cpb_features, non_cpb_features, matched_ids = load_embeddings_and_features(
        sequence_ids,
        args.embeddings,
        args.features,
    )

    # z-score normalize raw bio features with the training-set statistics
    # stored in the checkpoint (same semantics as training and the official
    # prediction scripts).
    cpb_features = normalize_bio(cpb_features, norm_stats["cpb_mean"], norm_stats["cpb_std"])
    non_cpb_features = normalize_bio(non_cpb_features, norm_stats["non_cpb_mean"], norm_stats["non_cpb_std"])

    # Run prediction
    print(f"\n[PREDICT] Running inference...")
    probabilities = predict_batch(
        model,
        embeddings,
        cpb_features,
        non_cpb_features,
        device=args.device,
        batch_size=args.batch_size,
    )

    # Create results dataframe
    results = pd.DataFrame({
        "sequence_id": matched_ids,
        "human_probability": probabilities,
        "predicted_host": ["Human" if p >= args.threshold else "Non-Human" for p in probabilities],
        "confidence": [classify_confidence(p, args.threshold) for p in probabilities],
    })

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    # Print summary
    n_human = (results["predicted_host"] == "Human").sum()
    n_non_human = (results["predicted_host"] == "Non-Human").sum()
    avg_confidence = results["human_probability"].mean()

    print(f"\n{'='*60}")
    print("Prediction Summary")
    print(f"{'='*60}")
    print(f"  Total sequences:     {len(results)}")
    print(f"  Predicted Human:     {n_human} ({n_human/len(results)*100:.1f}%)")
    print(f"  Predicted Non-Human: {n_non_human} ({n_non_human/len(results)*100:.1f}%)")
    print(f"  Average probability: {avg_confidence:.3f}")
    print(f"\n  Results saved to: {args.output}")
    print(f"{'='*60}\n")

    # Show top predictions
    print("Top 5 Human predictions:")
    top_human = results.nlargest(5, "human_probability")
    for _, row in top_human.iterrows():
        print(f"  {row['sequence_id']}: {row['human_probability']:.3f} ({row['confidence']})")

    print("\nTop 5 Non-Human predictions:")
    top_non_human = results.nsmallest(5, "human_probability")
    for _, row in top_non_human.iterrows():
        print(f"  {row['sequence_id']}: {row['human_probability']:.3f} ({row['confidence']})")


if __name__ == "__main__":
    main()


