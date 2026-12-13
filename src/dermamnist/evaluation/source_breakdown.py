import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from dermamnist.config.loading.settings_loader import dataset_settings


def metrics_by_source(y_true: np.ndarray, probs: np.ndarray, sources: np.ndarray) -> dict[str, dict[str, float]]:
    classes = dataset_settings().classes
    out = {}
    for s in np.unique(sources):
        y, pred = y_true[sources == s], probs[sources == s].argmax(1)
        present = np.unique(y).tolist()
        recall = precision_recall_fscore_support(y, pred, labels=list(range(len(classes))), average=None,
                                                 zero_division=0)[1]
        out[s] = {
            "n": int(len(y)),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1_present": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            **{f"recall_{c}": float(recall[i]) if i in present else float("nan") for i, c in enumerate(classes)},
        }
    return out
