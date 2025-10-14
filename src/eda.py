
"""Lightweight EDA helpers to generate summary artifacts for interviews.

The goal is not heavy plotting, but quick, explainable statistics saved to CSV/JSON.
"""
from pathlib import Path
from typing import Dict

import pandas as pd

from .config import REPORTS_DIR, TARGET_COL


def basic_eda(df: pd.DataFrame) -> Dict[str, str]:
    """Run a few simple EDA steps and save them to the reports directory.

    Returns a dictionary of file paths that were written. These files are easy
    to show in an interview or attach in a portfolio.
    """
    outputs: Dict[str, str] = {}

    # 1. Overall summary statistics
    summary = df.describe(include="all")
    summary_path = REPORTS_DIR / "eda_summary.csv"
    summary.to_csv(summary_path, index=True)
    outputs["summary"] = str(summary_path)

    # 2. Target distribution (if target exists)
    if TARGET_COL in df.columns:
        target_counts = df[TARGET_COL].value_counts(normalize=True) * 100
        target_df = target_counts.rename("percentage").reset_index().rename(
            columns={"index": TARGET_COL}
        )
        target_path = REPORTS_DIR / "eda_target_distribution.csv"
        target_df.to_csv(target_path, index=False)
        outputs["target_distribution"] = str(target_path)

    # 3. Numeric feature correlations with target (if binary)
    if TARGET_COL in df.columns and df[TARGET_COL].nunique() == 2:
        # Only use numeric columns for correlation
        numeric_df = df.select_dtypes(include=["int64", "float64"]).copy()
        if TARGET_COL in numeric_df.columns:
            corr_series = numeric_df.corr()[TARGET_COL].sort_values(ascending=False)
            corr_path = REPORTS_DIR / "eda_target_correlations.csv"
            corr_series.to_csv(corr_path, header=["correlation_with_target"])
            outputs["target_correlations"] = str(corr_path)

    return outputs
