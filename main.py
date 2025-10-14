
"""Entry point for the refactored credit risk modeling project.

This script is intentionally kept simple and linear so that it is easy to
walk through in an interview. The flow is:

1. Load data
2. Run lightweight EDA and save summary files
3. Split into train/validation/test
4. Build preprocessing + models
5. Train multiple models
6. Evaluate them and print metrics
7. Run a simple threshold-tuning experiment on the best model
8. Turn probabilities into business-friendly risk buckets
9. Save everything (metrics + buckets) to the reports folder
10. Persist the best model to disk

This is more than just a plain model: it shows end-to-end thinking,
from raw data to business interpretation.
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, REPORTS_DIR
from src.data_prep import (
    load_data,
    split_features_target,
    train_test_split_data,
    compute_class_balance,
)
from src.modeling import build_models
from src.evaluate import (
    evaluate_model,
    tune_threshold_for_f1,
    compute_risk_buckets,
)
from src.eda import basic_eda

import joblib


def main():
    print("\n📥 Loading data...")
    df = load_data()
    print(f"Data shape: {df.shape}")

    # 1) Lightweight EDA
    print("\n🔍 Running lightweight EDA (summaries + target distribution)...")
    eda_outputs = basic_eda(df)
    print("EDA artifacts saved to:")
    for name, path in eda_outputs.items():
        print(f"  - {name}: {path}")

    # 2) Split into features/target
    X, y = split_features_target(df)

    # Show simple class balance
    class_balance = compute_class_balance(y)
    print("\n⚖️ Class balance (percentage by class):", class_balance)

    # 3) Train/validation/test split
    # First split into train+temp, then split temp into validation+test
    X_train, X_temp, y_train, y_temp = train_test_split_data(X, y, test_size=0.3)
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    print("\n📊 Split sizes:")
    print("  - Train:", X_train.shape)
    print("  - Valid:", X_valid.shape)
    print("  - Test: ", X_test.shape)

    # 4) Build models
    print("\n🧱 Building preprocessing pipeline and candidate models...")
    models = build_models(X_train)

    results = {}
    best_model_name = None
    best_f1 = -1.0

    # 5) Train/evaluate all models on the test set (for simplicity)
    for name, model in models.items():
        print(f"\n🚀 Training model: {name}")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics
        print(f"Metrics for {name}: {json.dumps(metrics, indent=2)}")

        if metrics.get("f1", 0) > best_f1:
            best_f1 = metrics["f1"]
            best_model_name = name

    print("\n🏆 Best model by F1-score:", best_model_name, "with F1 =", round(best_f1, 4))

    # 6) Threshold tuning & risk buckets (only for best model)
    risk_report = {}
    if best_model_name is not None:
        best_model = models[best_model_name]

        # Threshold tuning on validation set (if probabilities available)
        print("\n🎯 Running simple threshold tuning on validation set...")
        best_threshold, tuned_f1 = tune_threshold_for_f1(best_model, X_valid, y_valid)
        risk_report["best_threshold"] = round(float(best_threshold), 3)
        risk_report["tuned_f1_on_valid"] = (
            None if np.isnan(tuned_f1) else round(float(tuned_f1), 4)
        )
        print("  - Best threshold:", best_threshold)
        print("  - F1 at best threshold (validation):", tuned_f1)

        # Risk buckets on the held-out test set
        if hasattr(best_model, "predict_proba"):
            print("\n🧮 Computing risk buckets on the test set...")
            y_test_proba = best_model.predict_proba(X_test)[:, 1]
            buckets = compute_risk_buckets(y_test, y_test_proba)
            risk_report["risk_buckets"] = buckets
            print("Risk bucket summary:")
            print(json.dumps(buckets, indent=2))

        # Save best model
        model_path = MODELS_DIR / f"{best_model_name}.joblib"
        joblib.dump(best_model, model_path)
        print(f"\n💾 Saved best model to: {model_path}")

    # 7) Save metrics report
    report_path = REPORTS_DIR / "model_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"📊 Saved metrics report to: {report_path}")

    # 8) Save risk / threshold report
    risk_path = REPORTS_DIR / "risk_report.json"
    with open(risk_path, "w") as f:
        json.dump(risk_report, f, indent=2)
    print(f"📌 Saved risk / threshold report to: {risk_path}")


if __name__ == "__main__":
    main()
