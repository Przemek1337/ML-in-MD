import torch.nn as nn

from dermamnist.config.loading.settings_loader import model_registry


def head_and_backbone_groups(model: nn.Module, name: str, lr_head: float, lr_backbone: float) -> list[dict]:
    head = list(model.get_submodule(model_registry().heads[name]).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": head, "lr": lr_head}, {"params": backbone, "lr": lr_backbone}]
