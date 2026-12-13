import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dermamnist.data.loading.class_balancing import class_weights


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        return (-(1 - log_p.exp()) ** self.gamma * log_p).mean()


def build_criterion(imbalance: str, train_labels: np.ndarray) -> nn.Module:
    if imbalance == "weighted_loss":
        return nn.CrossEntropyLoss(weight=class_weights(train_labels))
    if imbalance == "focal":
        return FocalLoss()
    return nn.CrossEntropyLoss()
