import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from dermamnist.config.loading.settings_loader import dataset_settings


def class_counts(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=dataset_settings().num_classes)
    if (counts == 0).any():
        raise ValueError(f"brak próbek klas {np.where(counts == 0)[0].tolist()}")
    return counts


def class_weights(labels: np.ndarray) -> torch.Tensor:
    return torch.tensor(len(labels) / (dataset_settings().num_classes * class_counts(labels)), dtype=torch.float32)


def balanced_sampler(labels: np.ndarray, seed: int) -> WeightedRandomSampler:
    weights = 1.0 / class_counts(labels)[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(labels),
                                 replacement=True, generator=torch.Generator().manual_seed(seed))
