"""Trening jednej pary (model, seed): wynik ląduje w run_dir, zbiór testowy nie jest tu używany."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from dermamnist import CLASSES, NUM_CLASSES
from dermamnist.config import Config
from dermamnist.data.dataset import DermaDataset, SplitData
from dermamnist.data.transforms import build_transforms
from dermamnist.evaluation.metrics import compute_metrics
from dermamnist.models import build_model, param_groups
from dermamnist.training.losses import build_criterion, build_sampler
from dermamnist.utils import get_device, seed_everything


def make_loader(data: SplitData, cfg: Config, train: bool, seed: int = 0) -> DataLoader:
    transform = build_transforms(train, cfg.data.size, cfg.data.norm, cfg.augment)
    kwargs = dict(batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=cfg.data.num_workers > 0)
    if not train:
        return DataLoader(DermaDataset(data, transform), shuffle=False, **kwargs)
    generator = torch.Generator().manual_seed(seed)
    if cfg.train.imbalance == "sampler":
        return DataLoader(DermaDataset(data, transform), sampler=build_sampler(data.labels, seed),
                          drop_last=True, generator=generator, **kwargs)
    return DataLoader(DermaDataset(data, transform), shuffle=True, drop_last=True, generator=generator, **kwargs)


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup_epochs: int, epochs: int):
    """LR rośnie liniowo przez warmup_epochs, potem spada kosinusowo do zera; krok co epokę."""
    def factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_grad_scaler(enabled: bool):
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, torch.Tensor]:
    """Etykiety i logity (float32, CPU) dla całego loadera."""
    model.eval()
    ys, logits = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(logits)


def train_run(cfg: Config, model_name: str, seed: int, splits: dict[str, SplitData], run_dir: Path) -> dict:
    """Trenuje, wybiera najlepszą epokę po cfg.train.select_metric na val i zapisuje w run_dir:
    config.yaml, history.csv, best.pt, val_predictions.npz, metrics.json (ten ostatni = przebieg zakończony)."""
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    device = get_device()
    amp = cfg.train.amp and device.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")

    train_loader = make_loader(splits["train"], cfg, train=True, seed=seed)
    val_loader = make_loader(splits["val"], cfg, train=False)
    model = build_model(model_name, NUM_CLASSES, cfg.train.pretrained).to(device)
    criterion = build_criterion(cfg.train.imbalance, splits["train"].labels).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, model_name, cfg.train.lr_head, cfg.train.lr_backbone),
                                  weight_decay=cfg.train.weight_decay)
    scheduler = warmup_cosine(optimizer, cfg.train.warmup_epochs, cfg.train.epochs)
    scaler = make_grad_scaler(amp)

    select = cfg.train.select_metric
    history, best, best_state, best_epoch, wait = [], -math.inf, None, 0, 0
    started = time.time()
    for epoch in range(1, cfg.train.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, amp)
        y_val, logits = predict(model, val_loader, device, amp)
        val_loss = criterion(logits.to(device), torch.from_numpy(y_val).to(device)).item()
        probs = torch.softmax(logits, dim=1).numpy()
        metrics = compute_metrics(y_val, probs)
        history.append({"epoch": epoch, "lr_backbone": optimizer.param_groups[1]["lr"], "train_loss": train_loss,
                        "val_loss": val_loss, **{f"val_{k}": v for k, v in metrics.items()},
                        "seconds": time.time() - t0})
        scheduler.step()

        improved = metrics[select] > best
        if improved:
            best, best_epoch, wait = metrics[select], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics, best_probs = metrics, probs
        else:
            wait += 1
        print(f"[{model_name} seed {seed}] epoka {epoch}/{cfg.train.epochs} | loss train {train_loss:.3f} "
              f"val {val_loss:.3f} | val macro-F1 {metrics['macro_f1']:.3f} bal.acc {metrics['balanced_accuracy']:.3f}"
              f"{' *' if improved else ''} | {time.time() - t0:.0f} s", flush=True)
        if wait >= cfg.train.patience:
            print(f"[{model_name} seed {seed}] early stopping: {wait} epok bez poprawy {select}")
            break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    torch.save({"state_dict": best_state, "model": model_name, "epoch": best_epoch, "classes": CLASSES},
               run_dir / "best.pt")
    np.savez(run_dir / "val_predictions.npz", y_true=y_val, probs=best_probs, sources=splits["val"].sources)
    summary = {"best_epoch": best_epoch, "epochs_run": len(history),
               "minutes": round((time.time() - started) / 60, 2), **{f"val_{k}": v for k, v in best_metrics.items()}}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
