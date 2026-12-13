import numpy as np
import torch


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, torch.Tensor]:
    model.eval()
    ys, logits = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(logits)
