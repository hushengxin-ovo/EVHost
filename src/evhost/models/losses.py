"""Loss functions used by EVHost training scripts."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def binary_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary cross-entropy loss with optional label smoothing."""
    labels = labels.float()
    if label_smoothing > 0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def nnpu_loss(logits: torch.Tensor, labels: torch.Tensor, prior: float, beta: float = 0.0) -> torch.Tensor:
    """Non-negative positive-unlabeled risk estimator (softplus surrogate).

    Unused by training scripts; kept for reference. The published nnPU
    experiments use the sigmoid-surrogate variant ``nnpu_probability_loss``.
    """
    labels = labels.float()
    positive_mask = labels > 0.5
    unlabeled_mask = ~positive_mask

    positive_logits = logits[positive_mask]
    unlabeled_logits = logits[unlabeled_mask]

    if positive_logits.numel() == 0 or unlabeled_logits.numel() == 0:
        return F.binary_cross_entropy_with_logits(logits, labels)

    positive_loss_pos = F.softplus(-positive_logits).mean()
    positive_loss_neg = F.softplus(positive_logits).mean()
    unlabeled_loss_neg = F.softplus(unlabeled_logits).mean()

    positive_risk = prior * positive_loss_pos
    negative_risk = unlabeled_loss_neg - prior * positive_loss_neg
    if negative_risk < -beta:
        negative_risk = -beta * negative_risk
    else:
        negative_risk = torch.clamp(negative_risk, min=0.0)
    return positive_risk + negative_risk


def nnpu_probability_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    prior: float,
    beta: float = 0.0,
) -> torch.Tensor:
    """nnPU loss variant used by BioMLP-only and embedding-only ablations."""
    labels = labels.float()
    positive = labels == 1
    unlabeled = labels == 0
    n_positive = positive.sum().float() + 1e-8
    n_unlabeled = unlabeled.sum().float() + 1e-8

    probs = torch.sigmoid(logits)
    loss_pos = 1.0 - probs
    loss_neg = probs

    positive_risk = loss_pos[positive].sum() / n_positive
    negative_risk_positive = loss_neg[positive].sum() / n_positive
    negative_risk_unlabeled = loss_neg[unlabeled].sum() / n_unlabeled

    negative_risk = negative_risk_unlabeled - prior * negative_risk_positive
    objective = prior * positive_risk + negative_risk
    if negative_risk.item() < -beta:
        objective = prior * positive_risk - beta * negative_risk
    return objective
