"""Evaluation metrics for 5-class DR grading."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, precision_score, recall_score,
                             roc_auc_score)

from src.common import CLASS_NAMES, NUM_CLASSES


def compute_metrics(y_true, probs):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(1)
    onehot = np.eye(NUM_CLASSES)[y_true]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(NUM_CLASSES), zero_division=0)
    per_class = {}
    for c in range(NUM_CLASSES):
        per_class[CLASS_NAMES[c]] = {
            "precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "support": int(s[c]),
            "roc_auc": float(roc_auc_score(onehot[:, c], probs[:, c])) if 0 < onehot[:, c].sum() < len(y_true) else None,
            "pr_auc": float(average_precision_score(onehot[:, c], probs[:, c])) if onehot[:, c].sum() > 0 else None,
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "macro_roc_auc_ovr": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "macro_pr_auc": float(np.mean([v["pr_auc"] for v in per_class.values()])),
        "referable_dr_auc": float(roc_auc_score(y_true >= 2, probs[:, 2:].sum(1))),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).tolist(),
        "per_class": per_class,
    }
