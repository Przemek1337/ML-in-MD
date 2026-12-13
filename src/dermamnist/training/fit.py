import time
from pathlib import Path

import torch

from dermamnist.config import ExperimentConfig, dataset_settings
from dermamnist.data.loaders import make_loader
from dermamnist.data.split import SplitData
from dermamnist.evaluation.metrics import compute_metrics
from dermamnist.models import build_model, param_groups
from dermamnist.training.artifacts import BestEpoch, RunSummary, save_config, save_run
from dermamnist.training.losses import build_criterion
from dermamnist.training.loop import predict, train_one_epoch
from dermamnist.training.schedulers import warmup_cosine
from dermamnist.utils.reproducibility import get_device, seed_everything


def fit(cfg: ExperimentConfig, model_name: str, seed: int, splits: dict[str, SplitData], run_dir: Path) -> RunSummary:
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    device = get_device()
    amp = cfg.train.amp and device.type == "cuda"
    save_config(run_dir, cfg)

    train_loader = make_loader(splits["train"], cfg, train=True, seed=seed)
    val_loader = make_loader(splits["val"], cfg, train=False)
    model = build_model(model_name, dataset_settings().num_classes, cfg.train.pretrained).to(device)
    criterion = build_criterion(cfg.train.imbalance, splits["train"].labels).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, model_name, cfg.train.lr_head, cfg.train.lr_backbone),
                                  weight_decay=cfg.train.weight_decay)
    scheduler = warmup_cosine(optimizer, cfg.train.warmup_epochs, cfg.train.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    select = cfg.train.select_metric
    tag = f"[{model_name} seed {seed}]"
    history: list[dict] = []
    best: BestEpoch | None = None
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

        improved = best is None or metrics[select] > best.metrics[select]
        if improved:
            best = BestEpoch(epoch=epoch, metrics=metrics, probs=probs,
                             state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"{tag} epoka {epoch}/{cfg.train.epochs} | loss train {train_loss:.3f} val {val_loss:.3f} "
              f"| val macro-F1 {metrics['macro_f1']:.3f} bal.acc {metrics['balanced_accuracy']:.3f}"
              f"{' *' if improved else ''} | {time.time() - t0:.0f} s", flush=True)
        if epoch - best.epoch >= cfg.train.patience:
            print(f"{tag} early stopping: {cfg.train.patience} epok bez poprawy {select}")
            break

    summary = RunSummary(best_epoch=best.epoch, epochs_run=len(history),
                         minutes=round((time.time() - started) / 60, 2), val=best.metrics)
    save_run(run_dir, model_name, history, best, y_val, splits["val"].sources, summary)
    return summary
