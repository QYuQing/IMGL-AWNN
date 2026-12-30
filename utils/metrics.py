"""Evaluation metrics for Drug-Disease Association (DDA) prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC and AUPR (both trapezoidal PR-AUC and Average Precision)."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()

    roc_auc = float(roc_auc_score(yt, ys))
    precision, recall, _ = precision_recall_curve(yt, ys)
    aupr_trapz = float(auc(recall, precision))
    ap = float(average_precision_score(yt, ys))
    return {
        "auc": roc_auc,
        "aupr": aupr_trapz,
        "ap": ap,
    }
