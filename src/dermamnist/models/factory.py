import torch.nn as nn
from torchvision import models

from dermamnist.config import models_settings


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    head = models_settings().heads[name]
    model = models.get_model(name, weights="DEFAULT" if pretrained else None)
    parent, _, attr = head.rpartition(".")
    old = model.get_submodule(head)
    setattr(model.get_submodule(parent), attr, nn.Linear(old.in_features, num_classes))
    return model


def param_groups(model: nn.Module, name: str, lr_head: float, lr_backbone: float) -> list[dict]:
    head = list(model.get_submodule(models_settings().heads[name]).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": head, "lr": lr_head}, {"params": backbone, "lr": lr_backbone}]
