"""Shared neural network modules for EVHost fusion models."""

from __future__ import annotations

import torch
import torch.nn as nn


class BioMLP(nn.Module):
    """MLP encoder for genomic feature vectors."""

    def __init__(self, k_in: int, d_bio: int = 256, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(k_in),
            nn.Linear(k_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_bio),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Encode genomic features."""
        return self.net(features)


class FusionClassifier(nn.Module):
    """Classifier that combines Evo2 embeddings with genomic features."""

    def __init__(
        self,
        d_evo: int = 1920,
        k_bio: int = 211,
        d_bio: int = 256,
        fusion_hidden: int = 512,
        evo_reduced_dim: int = 512,
        evo_dropout: float = 0.35,
        head_dropout: float = 0.4,
        bio_dropout: float = 0.3,
        bio_hidden: int = 256,
        cpb_dim: int = 256,
        cpb_compressed_dim: int = 64,
    ):
        """Initialise the fusion classifier.

        ``fusion_hidden`` is accepted for backward compatibility only. The
        classification head has fixed dimensions (768 -> 256 -> 64 -> 1) and
        this argument is currently ignored; changing the head layout would
        break loading of the released checkpoints.
        """
        super().__init__()
        self.evo_reducer = nn.Sequential(
            nn.LayerNorm(d_evo),
            nn.Linear(d_evo, evo_reduced_dim),
            nn.GELU(),
            nn.Dropout(evo_dropout),
        )
        self.cpb_compressor = nn.Sequential(
            nn.LayerNorm(cpb_dim),
            nn.Linear(cpb_dim, cpb_compressed_dim),
            nn.GELU(),
            nn.Dropout(evo_dropout),
        )
        self.bio = BioMLP(k_in=k_bio, d_bio=d_bio, hidden=bio_hidden, dropout=bio_dropout)
        fusion_dim = evo_reduced_dim + d_bio
        # The released checkpoints use a fixed 256 -> 64 head even though older
        # scripts kept a `fusion_hidden` argument in their constructor.
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(head_dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        evo_emb: torch.Tensor,
        cpb_feats: torch.Tensor,
        non_cpb_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Return one host-infection logit per sequence."""
        z_evo = self.evo_reducer(evo_emb)
        z_cpb = self.cpb_compressor(cpb_feats)
        z_bio = self.bio(torch.cat([z_cpb, non_cpb_feats], dim=-1))
        return self.head(torch.cat([z_evo, z_bio], dim=-1)).squeeze(-1)
