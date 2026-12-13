import math

import torch


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup_epochs: int, epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
