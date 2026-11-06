"""PyTorch dataset classes for EVHost models."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class FusionDataset(Dataset):
    """Dataset for Evo2 embeddings and split genomic feature tensors."""

    def __init__(
        self,
        embeddings: np.ndarray | torch.Tensor,
        cpb_feats: np.ndarray | torch.Tensor,
        non_cpb_feats: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
    ):
        self.embeddings = (
            torch.from_numpy(embeddings).float()
            if isinstance(embeddings, np.ndarray)
            else embeddings.float()
        )
        self.cpb_feats = (
            torch.from_numpy(cpb_feats).float()
            if isinstance(cpb_feats, np.ndarray)
            else cpb_feats.float()
        )
        self.non_cpb_feats = (
            torch.from_numpy(non_cpb_feats).float()
            if isinstance(non_cpb_feats, np.ndarray)
            else non_cpb_feats.float()
        )
        self.labels = (
            torch.from_numpy(labels.astype(np.float32))
            if isinstance(labels, np.ndarray)
            else labels.float()
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.embeddings[idx],
            self.cpb_feats[idx],
            self.non_cpb_feats[idx],
            self.labels[idx],
        )
