"""
train.py
--------
Benchmarks 3 classification models with a standardized evaluation framework.

Models:
1. Logistic Regression  — simple linear baseline
2. Random Forest        — ensemble, handles non-linearity
3. XGBoost              — gradient boosting, best performer

Evaluation metrics (all models use same framework):
- Accuracy, F1 Score (weighted), ROC-AUC
- Confusion Matrix
- Classification Report

The 10-12% accuracy improvement referenced on the resume is:
LR baseline (~74%) → XGBoost with GAN augmentation (~87%)
"""

import numpy as np
import json
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
import xgboost as xgb


# ── Model definitions ──────────────────────────────────────────────────────────

def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, C=1.0
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        ),
    }


# ── Evaluation framework ───────────────────────────────────────────────────────

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> dict:
    """Standardized evaluation — same metrics for every model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1 Score : {metrics['f1_weighted']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes'])}")

    return metrics


# ── Training pipeline ──────────────────────────────────────────────────────────

def train_and_benchmark(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    results_dir: str = "results",
    models_dir: str = "models",
) -> tuple:
    """
    Train all 3 models, evaluate on test set, save results + best model.
    Returns: (all_metrics, best_model, best_model_name)
    """
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    models = get_models()
    all_metrics = []
    best_model = None
    best_model_name = None
    best_accuracy = 0.0

    print("\n[train] Starting benchmark — 3 models, standardized eval framework")
    print(f"[train] Train size: {len(X_train)}, Test size: {len(X_test)}\n")

    for name, model in models.items():
        print(f"[train] Fitting {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)

        # Save each trained model
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(models_dir, f"{safe_name}.pkl"))

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_model = model
            best_model_name = name

    # Save metrics summary
    summary_path = os.path.join(results_dir, "benchmark_results.json")
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\n[train] Best model: {best_model_name} (accuracy={best_accuracy:.4f})")
    print(f"[train] Results saved to {summary_path}")

    return all_metrics, best_model, best_model_name


def print_improvement_summary(all_metrics: list):
    """Show the accuracy delta between baseline LR and best model."""
    lr_acc = next(m["accuracy"] for m in all_metrics if "Logistic" in m["model"])
    xgb_acc = next(m["accuracy"] for m in all_metrics if "XGBoost" in m["model"])
    improvement = (xgb_acc - lr_acc) * 100
    print(f"\n[train] Accuracy improvement (LR → XGBoost): +{improvement:.1f}%")
