"""Shared ablation model architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmbeddingClassifier(nn.Module):
    """Classifier that uses mean-pooled Evo2 embeddings only."""

    def __init__(
        self,
        d_in: int = 1920,
        hidden: int = 512,
        dropout: float = 0.5,
        verbose: bool = False,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        if verbose:
            print(f"[MODEL] EmbeddingClassifier: d_in={d_in}, hidden={hidden}, dropout={dropout}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per embedding."""
        return self.net(x).squeeze(-1)


class BioClassifier(nn.Module):
    """Classifier that uses genomic features only."""

    def __init__(
        self,
        k_bio: int,
        classifier_hidden: int = 128,
        dropout: float = 0.3,
        verbose: bool = False,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(k_bio),
            nn.Linear(k_bio, classifier_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, 1),
        )
        if verbose:
            print(
                f"[MODEL] BioClassifier: k_bio={k_bio}, "
                f"classifier_hidden={classifier_hidden}, dropout={dropout}"
            )

    def forward(self, bio_feats: torch.Tensor) -> torch.Tensor:
        """Return one logit per genomic feature vector."""
        return self.classifier(bio_feats).squeeze(-1)
