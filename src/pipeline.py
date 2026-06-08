"""
pipeline.py
-----------
Orchestrates the full end-to-end ML pipeline:
1. Download / load data
2. Preprocess (clean + scale + split)
3. GAN augmentation (balance minority class)
4. Benchmark 3 models
5. Explainability (SHAP + LIME) on best model
"""

import os
import urllib.request
import numpy as np

from src.preprocess import run_preprocessing
from src.gan import augment_training_data
from src.train import train_and_benchmark, print_improvement_summary
from src.explain import run_explainability


DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
DATA_PATH = "data/diabetes.csv"
COLUMN_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]


def download_data():
    """Download PIMA Indians Diabetes dataset if not present."""
    os.makedirs("data", exist_ok=True)
    if os.path.exists(DATA_PATH):
        print(f"[pipeline] Dataset already exists at {DATA_PATH}")
        return

    print(f"[pipeline] Downloading dataset from UCI/GitHub mirror...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)

    # Add header row (raw file has no header)
    with open(DATA_PATH, "r") as f:
        content = f.read()
    with open(DATA_PATH, "w") as f:
        f.write(",".join(COLUMN_NAMES) + "\n" + content)

    print(f"[pipeline] Dataset saved to {DATA_PATH}")


def run_pipeline(use_gan: bool = True, gan_epochs: int = 300):
    """
    Full pipeline.
    
    Args:
        use_gan: Whether to apply GAN augmentation (set False to skip for speed)
        gan_epochs: GAN training epochs
    """
    print("\n" + "="*60)
    print("  DIABETES PREDICTION — EXPLAINABLE AI PIPELINE")
    print("="*60)

    # Step 1: Data
    download_data()
    X_train, X_test, y_train, y_test, scaler, feature_names = run_preprocessing(DATA_PATH)

    # Step 2: GAN augmentation
    if use_gan:
        print("\n[pipeline] ── Step 2: GAN Data Augmentation ────────────────")
        X_train_aug, y_train_aug = augment_training_data(X_train, y_train, epochs=gan_epochs)
    else:
        print("\n[pipeline] Skipping GAN augmentation (use_gan=False)")
        X_train_aug, y_train_aug = X_train, y_train

    # Step 3: Benchmark
    print("\n[pipeline] ── Step 3: Model Benchmarking ───────────────────────")
    all_metrics, best_model, best_model_name = train_and_benchmark(
        X_train_aug, X_test, y_train_aug, y_test
    )
    print_improvement_summary(all_metrics)

    # Step 4: Explainability (on best model)
    print(f"\n[pipeline] ── Step 4: Explainability ({best_model_name}) ─────")
    run_explainability(best_model, X_train_aug, X_test, y_test, feature_names)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print(f"  Best model : {best_model_name}")
    print(f"  Outputs    : results/  models/")
    print("="*60 + "\n")

    return all_metrics, best_model
