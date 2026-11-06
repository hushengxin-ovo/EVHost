"""Model inference utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def predict_with_model(
    model: nn.Module,
    embeddings: np.ndarray,
    cpb_features: np.ndarray | None = None,
    non_cpb_features: np.ndarray | None = None,
    batch_size: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """Run model inference and return predicted probabilities."""
    model.eval()

    if cpb_features is not None and non_cpb_features is not None:
        dataset = TensorDataset(
            torch.as_tensor(embeddings).float(),
            torch.as_tensor(cpb_features).float(),
            torch.as_tensor(non_cpb_features).float(),
        )
    else:
        dataset = TensorDataset(torch.as_tensor(embeddings).float())

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_probs = []

    for batch in loader:
        if len(batch) == 3:
            emb, cpb, non_cpb = batch
            logits = model(emb.to(device), cpb.to(device), non_cpb.to(device))
        else:
            emb = batch[0]
            logits = model(emb.to(device))

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)

    return np.array(all_probs)
