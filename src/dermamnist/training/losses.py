"""Kompensacja niezbalansowania klas - zawsze dokładnie jeden sposób naraz (config: train.imbalance)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from dermamnist import NUM_CLASSES

IMBALANCE_MODES = ("weighted_loss", "sampler", "focal", "none")


def class_counts(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError(f"brak próbek klas {np.where(counts == 0)[0].tolist()}")
    return counts


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """n / (K · n_k): klasa rzadka waży proporcjonalnie więcej, średnia waga próbki = 1."""
    return torch.tensor(len(labels) / (NUM_CLASSES * class_counts(labels)), dtype=torch.float32)


class FocalLoss(nn.Module):
    """Lin i in. 2017: CE przemnożona przez (1 - p_prawdziwej_klasy)^gamma - wycisza łatwe przykłady."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        return (-(1 - log_p.exp()) ** self.gamma * log_p).mean()


def build_criterion(imbalance: str, train_labels: np.ndarray) -> nn.Module:
    if imbalance not in IMBALANCE_MODES:
        raise ValueError(f"nieznany tryb {imbalance!r}; dozwolone: {', '.join(IMBALANCE_MODES)}")
    if imbalance == "weighted_loss":
        return nn.CrossEntropyLoss(weight=class_weights(train_labels))
    if imbalance == "focal":
        return FocalLoss()
    return nn.CrossEntropyLoss()


def build_sampler(train_labels: np.ndarray, seed: int) -> WeightedRandomSampler:
    """Losowanie z wagą 1 / n_klasy: w epoce każda klasa jest mniej więcej równie częsta."""
    weights = 1.0 / class_counts(train_labels)[train_labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(train_labels),
                                 replacement=True, generator=torch.Generator().manual_seed(seed))
