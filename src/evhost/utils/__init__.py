"""Shared utility functions for EVHost scripts."""

from .config import get_config
from .data_loading import (
    extract_year_from_date,
    load_embeddings_and_labels,
    read_metadata_table,
)
from .datasets import FusionDataset
from .evaluation import evaluate, find_optimal_threshold
from .features import (
    concat_bio_features,
    compute_bio_norm_params,
    load_bio_features_by_ids,
    normalize_bio,
)
from .inference import predict_with_model
from .reproducibility import set_seed
from .sequence_io import read_fasta
from .visualization import plot_score_distribution, print_host_table

__all__ = [
    "FusionDataset",
    "concat_bio_features",
    "compute_bio_norm_params",
    "evaluate",
    "extract_year_from_date",
    "find_optimal_threshold",
    "get_config",
    "load_bio_features_by_ids",
    "load_embeddings_and_labels",
    "normalize_bio",
    "plot_score_distribution",
    "predict_with_model",
    "print_host_table",
    "read_fasta",
    "read_metadata_table",
    "set_seed",
]
