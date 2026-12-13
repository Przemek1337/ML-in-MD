import torch
from torchvision.transforms import v2

from dermamnist.config.loading.settings_loader import dataset_settings
from dermamnist.config.schemas.experiment_config import AugmentConfig


class RandomRot90:
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return torch.rot90(img, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def build_transforms(train: bool, size: int, norm: str, aug: AugmentConfig) -> v2.Compose:
    stats = dataset_settings().normalization[norm]
    ops = [v2.ToImage()]
    if train:
        ops += [
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            RandomRot90(),
            v2.RandomResizedCrop(size, scale=aug.crop_scale, ratio=aug.crop_ratio, antialias=True),
            v2.ColorJitter(brightness=aug.brightness, contrast=aug.contrast, saturation=aug.saturation),
        ]
    else:
        ops.append(v2.Resize((size, size), antialias=True))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(stats.mean, stats.std)]
    return v2.Compose(ops)
