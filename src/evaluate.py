
"""Model evaluation utilities."""
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    """Return a dictionary of standard classification metrics."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    # Compute ROC-AUC only if probability estimates are available
    if hasattr(model, "predict_proba") or hasattr(model, "decision_function"):

        try:
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)
            metrics["roc_auc"] = roc_auc_score(y_test, y_score)
        except Exception:
            metrics["roc_auc"] = np.nan
    else:
        metrics["roc_auc"] = np.nan

    return metrics


def tune_threshold_for_f1(model, X_valid, y_valid) -> Tuple[float, float]:
    """Simple threshold tuning loop to maximise F1-score.

    Returns (best_threshold, best_f1).
    """
    if not hasattr(model, "predict_proba"):
        # fallback to default 0.5 if probabilities are not available
        return 0.5, np.nan

    y_proba = model.predict_proba(X_valid)[:, 1]
    best_f1 = -1.0
    best_threshold = 0.5

    for threshold in np.linspace(0.1, 0.9, 17):
        y_pred = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_valid, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def compute_risk_buckets(y_true, y_proba):
    """Convert probabilities into business-friendly risk buckets.

    Buckets:
        - Low risk:    p < 0.3
        - Medium risk: 0.3 <= p < 0.7
        - High risk:   p >= 0.7

    Returns a dict with counts and default rates per bucket.
    """
    buckets = {
        "low": {"count": 0, "defaults": 0},
        "medium": {"count": 0, "defaults": 0},
        "high": {"count": 0, "defaults": 0},
    }

    for yt, p in zip(y_true, y_proba):
        if p < 0.3:
            key = "low"
        elif p < 0.7:
            key = "medium"
        else:
            key = "high"

        buckets[key]["count"] += 1
        if yt == 1:
            buckets[key]["defaults"] += 1

    # Convert to percentages
    for key, stats in buckets.items():
        count = stats["count"]
        defaults = stats["defaults"]
        if count > 0:
            stats["default_rate"] = round(defaults / count * 100, 2)
        else:
            stats["default_rate"] = 0.0

    return buckets
