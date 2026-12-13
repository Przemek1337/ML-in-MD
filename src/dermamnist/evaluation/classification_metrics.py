import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from dermamnist.config.loading.settings_loader import dataset_settings


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    settings = dataset_settings()
    labels = list(range(settings.num_classes))
    y_pred = probs.argmax(1)
    precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                              zero_division=0)
    m = {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": safe_auc(lambda: roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)),
    }
    for i, c in enumerate(settings.classes):
        m[f"recall_{c}"] = recall[i]
        m[f"precision_{c}"] = precision[i]

    malignant = settings.malignant_ids
    true_mal, pred_mal = np.isin(y_true, malignant), np.isin(y_pred, malignant)
    m["malignant_sensitivity"] = (pred_mal & true_mal).sum() / max(true_mal.sum(), 1)
    m["malignant_specificity"] = (~pred_mal & ~true_mal).sum() / max((~true_mal).sum(), 1)
    m["malignant_auc"] = safe_auc(lambda: roc_auc_score(true_mal, probs[:, malignant].sum(1)))
    return {k: float(v) for k, v in m.items()}


def safe_auc(fn) -> float:
    try:
        return fn()
    except ValueError:
        return float("nan")
