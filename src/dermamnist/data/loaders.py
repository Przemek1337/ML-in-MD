import torch
from torch.utils.data import DataLoader, Dataset

from dermamnist.config import ExperimentConfig
from dermamnist.data.sampling import build_sampler
from dermamnist.data.split import SplitData
from dermamnist.data.transforms import build_transforms


class DermaDataset(Dataset):
    def __init__(self, data: SplitData, transform):
        self.data, self.transform = data, transform

    def __len__(self) -> int:
        return len(self.data.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.data.images[i]), int(self.data.labels[i])


def make_loader(data: SplitData, cfg: ExperimentConfig, train: bool, seed: int = 0) -> DataLoader:
    dataset = DermaDataset(data, build_transforms(train, cfg.data.size, cfg.data.norm, cfg.augment))
    kwargs = dict(batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=cfg.data.num_workers > 0)
    if not train:
        return DataLoader(dataset, shuffle=False, **kwargs)
    generator = torch.Generator().manual_seed(seed)
    if cfg.train.imbalance == "sampler":
        return DataLoader(dataset, sampler=build_sampler(data.labels, seed), drop_last=True, generator=generator,
                          **kwargs)
    return DataLoader(dataset, shuffle=True, drop_last=True, generator=generator, **kwargs)
