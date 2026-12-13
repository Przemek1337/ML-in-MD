import torch
from torchvision.transforms import v2

from dermamnist.config import AugmentConfig

NORM_STATS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "dataset": ((0.7644, 0.5468, 0.5715), (0.1402, 0.1523, 0.1694)),
}


class RandomRot90:
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return torch.rot90(img, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def build_transforms(train: bool, size: int, norm: str, aug: AugmentConfig) -> v2.Compose:
    mean, std = NORM_STATS[norm]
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
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    return v2.Compose(ops)
