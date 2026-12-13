import torch
from torch.utils.data import Dataset

from dermamnist.data.loading.split_data import SplitData


class DermaDataset(Dataset):
    def __init__(self, data: SplitData, transform):
        self.data, self.transform = data, transform

    def __len__(self) -> int:
        return len(self.data.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.data.images[i]), int(self.data.labels[i])
