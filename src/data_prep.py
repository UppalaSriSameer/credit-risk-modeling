
"""Data loading and preprocessing utilities."""
from typing import Tuple, Dict

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .config import RAW_DATA_FILE, TARGET_COL, RANDOM_STATE


def load_data() -> pd.DataFrame:
    """Load the raw credit risk dataset as a pandas DataFrame."""
    df = pd.read_csv(RAW_DATA_FILE)
    return df


def split_features_target(df: pd.DataFrame):
    """Split DataFrame into features (X) and target (y)."""
    if TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in data.")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a preprocessing pipeline for numeric and categorical columns.

    - Numeric: impute missing values with median
    - Categorical: impute most frequent + one-hot encode
    """
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def train_test_split_data(X, y, test_size: float = 0.2):
    """Perform a train-test split with a fixed random seed."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def compute_class_balance(y) -> Dict[str, float]:
    """Return a simple dictionary showing class distribution (as percentages)."""
    value_counts = y.value_counts(normalize=True) * 100
    return {str(cls): round(pct, 2) for cls, pct in value_counts.items()}
