import torch
from torch.utils.data import DataLoader

from dermamnist.config.schemas.experiment_config import ExperimentConfig
from dermamnist.data.augmentation.image_transforms import build_transforms
from dermamnist.data.loading.class_balancing import balanced_sampler
from dermamnist.data.loading.split_data import SplitData
from dermamnist.data.loading.torch_dataset import DermaDataset


def make_loader(data: SplitData, cfg: ExperimentConfig, train: bool, seed: int = 0) -> DataLoader:
    dataset = DermaDataset(data, build_transforms(train, cfg.data.size, cfg.data.norm, cfg.augment))
    kwargs = dict(batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=cfg.data.num_workers > 0)
    if not train:
        return DataLoader(dataset, shuffle=False, **kwargs)
    generator = torch.Generator().manual_seed(seed)
    if cfg.train.imbalance == "sampler":
        return DataLoader(dataset, sampler=balanced_sampler(data.labels, seed), drop_last=True, generator=generator,
                          **kwargs)
    return DataLoader(dataset, shuffle=True, drop_last=True, generator=generator, **kwargs)
