import torch.nn as nn
from torchvision import models

from dermamnist.config.loading.settings_loader import model_registry


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    head = model_registry().heads[name]
    model = models.get_model(name, weights="DEFAULT" if pretrained else None)
    parent, _, attr = head.rpartition(".")
    old = model.get_submodule(head)
    setattr(model.get_submodule(parent), attr, nn.Linear(old.in_features, num_classes))
    return model
