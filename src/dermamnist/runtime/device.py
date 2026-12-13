import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_amp(enabled: bool, device: torch.device) -> bool:
    return enabled and device.type == "cuda"
