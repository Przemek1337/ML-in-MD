"""Modele z torchvision z nową warstwą wyjściową. Nowy model = jedna linijka w HEADS."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

# nazwa modelu w torchvision -> ścieżka do ostatniej warstwy Linear (głowy)
HEADS = {
    "resnet18": "fc",
    "efficientnet_b0": "classifier.1",
    "convnext_tiny": "classifier.2",
    "swin_t": "head",
}


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Wagi ImageNet pobierają się same przy pierwszym użyciu (do $TORCH_HOME, domyślnie ~/.cache/torch)."""
    if name not in HEADS:
        raise ValueError(f"nieznany model {name!r}; dostępne: {', '.join(HEADS)}")
    model = models.get_model(name, weights="DEFAULT" if pretrained else None)
    parent, _, attr = HEADS[name].rpartition(".")
    old = model.get_submodule(HEADS[name])
    setattr(model.get_submodule(parent), attr, nn.Linear(old.in_features, num_classes))
    return model


def param_groups(model: nn.Module, name: str, lr_head: float, lr_backbone: float) -> list[dict]:
    """Dwie grupy dla optymalizatora: nowa głowa (wyższy LR) i reszta sieci (niższy LR)."""
    head = list(model.get_submodule(HEADS[name]).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": head, "lr": lr_head}, {"params": backbone, "lr": lr_backbone}]
