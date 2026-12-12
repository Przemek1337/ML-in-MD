"""Metryki z prawdopodobieństw klas. Wszystkie liczone z tych samych predykcji, płaski słownik (wiersz CSV)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from dermamnist import CLASSES, MALIGNANT

MALIGNANT_IDS = [CLASSES.index(c) for c in MALIGNANT]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    labels = list(range(len(CLASSES)))
    y_pred = probs.argmax(1)
    precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    m = {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": _safe_auc(lambda: roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)),
    }
    for i, c in enumerate(CLASSES):
        m[f"recall_{c}"] = recall[i]
        m[f"precision_{c}"] = precision[i]

    # złośliwe (akiec + bcc + mel) kontra reszta, z tych samych predykcji 7-klasowych
    true_mal, pred_mal = np.isin(y_true, MALIGNANT_IDS), np.isin(y_pred, MALIGNANT_IDS)
    m["malignant_sensitivity"] = (pred_mal & true_mal).sum() / max(true_mal.sum(), 1)
    m["malignant_specificity"] = (~pred_mal & ~true_mal).sum() / max((~true_mal).sum(), 1)
    m["malignant_auc"] = _safe_auc(lambda: roc_auc_score(true_mal, probs[:, MALIGNANT_IDS].sum(1)))
    return {k: float(v) for k, v in m.items()}


def metrics_by_source(y_true: np.ndarray, probs: np.ndarray, sources: np.ndarray) -> dict[str, dict[str, float]]:
    """Metryki osobno dla każdego źródła zdjęć (vidir_modern, rosendahl, ...). Źródła mają różny skład klas
    (vidir_molemax to prawie same nv), więc macro-F1 liczone jest tylko po klasach obecnych w danym źródle,
    a recall klasy nieobecnej to NaN."""
    out = {}
    for s in np.unique(sources):
        y, pred = y_true[sources == s], probs[sources == s].argmax(1)
        present = np.unique(y).tolist()
        recall = precision_recall_fscore_support(y, pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)[1]
        out[s] = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
                  "macro_f1_present": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
                  **{f"recall_{c}": float(recall[i]) if i in present else float("nan") for i, c in enumerate(CLASSES)}}
    return out


def _safe_auc(fn) -> float:
    try:
        return fn()
    except ValueError:  # w podzbiorze brakuje którejś klasy
        return float("nan")
