
"""Model training utilities for credit risk modeling."""
from typing import Dict

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .data_prep import build_preprocessor


def build_models(X_train) -> Dict[str, Pipeline]:
    """Create a dictionary of candidate models wrapped in preprocessing pipelines.

    This function can easily be extended to add more algorithms in the future.
    """
    preprocessor = build_preprocessor(X_train)
    models: Dict[str, Pipeline] = {}

    log_reg = LogisticRegression(
        max_iter=300,
        n_jobs=-1,
        class_weight="balanced",  # handle imbalance in a simple way
    )
    models["logistic_regression"] = Pipeline(
        steps=[("preprocessor", preprocessor), ("model", log_reg)]
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    models["random_forest"] = Pipeline(
        steps=[("preprocessor", preprocessor), ("model", rf)]
    )

    return models
