"""
explain.py
----------
Explainability layer using LIME and SHAP on the best-performing model (XGBoost).

Why explainability matters in medical ML:
- Clinicians need to understand predictions, not just accuracy scores
- Regulatory requirements (EU AI Act, FDA guidance) often require explanations
- Helps detect model bias (e.g., over-relying on age or BMI)

SHAP (SHapley Additive exPlanations):
- Game-theory based: how much does each feature contribute to a prediction?
- GLOBAL: summary plot shows which features matter most across all predictions
- LOCAL: force plot / waterfall shows one specific patient's prediction breakdown

LIME (Local Interpretable Model-agnostic Explanations):
- Fits a simple linear model around a specific prediction
- Answers: "what features pushed this prediction toward diabetic/non-diabetic?"
- PURELY LOCAL — different for each patient
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
import os


def run_shap_analysis(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
    results_dir: str = "results",
):
    """
    Generate SHAP summary plot (global feature importance).
    Uses TreeExplainer — optimized for XGBoost/tree-based models.
    """
    os.makedirs(results_dir, exist_ok=True)
    print("[explain] Running SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # ── Summary Bar Plot (mean |SHAP| per feature) ──────────────────────────
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.title("SHAP Feature Importance (Mean |SHAP value|)", fontsize=14, pad=15)
    plt.tight_layout()
    bar_path = os.path.join(results_dir, "shap_feature_importance.png")
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explain] SHAP bar plot saved → {bar_path}")

    # ── Beeswarm / Dot Plot (distribution of SHAP values) ───────────────────
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Summary Plot (Feature Impact Distribution)", fontsize=14, pad=15)
    plt.tight_layout()
    beeswarm_path = os.path.join(results_dir, "shap_beeswarm.png")
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explain] SHAP beeswarm plot saved → {beeswarm_path}")

    return shap_values


def run_lime_analysis(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    results_dir: str = "results",
    n_samples: int = 3,
):
    """
    Generate LIME explanations for n_samples test instances.
    Shows 1 true positive (correctly predicted diabetic) and others randomly.
    """
    os.makedirs(results_dir, exist_ok=True)
    print(f"[explain] Running LIME on {n_samples} test samples...")

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No Diabetes", "Diabetes"],
        mode="classification",
        random_state=42,
    )

    # Pick indices to explain: prioritize a true positive
    y_pred = model.predict(X_test)
    tp_indices = np.where((y_pred == 1) & (y_test == 1))[0]
    explain_indices = list(tp_indices[:1])  # 1 true positive

    # Fill remaining with random samples
    remaining = np.random.choice(len(X_test), size=n_samples - len(explain_indices), replace=False)
    explain_indices += list(remaining)

    for i, idx in enumerate(explain_indices[:n_samples]):
        exp = explainer.explain_instance(
            X_test[idx],
            model.predict_proba,
            num_features=8,
        )

        fig = exp.as_pyplot_figure()
        actual = "Diabetic" if y_test[idx] == 1 else "No Diabetes"
        predicted = "Diabetic" if y_pred[idx] == 1 else "No Diabetes"
        fig.suptitle(
            f"LIME Explanation — Sample {idx}\nActual: {actual} | Predicted: {predicted}",
            fontsize=11,
        )
        fig.tight_layout()
        save_path = os.path.join(results_dir, f"lime_explanation_sample_{idx}.png")
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[explain] LIME plot saved → {save_path}")

    print("[explain] LIME analysis complete.")


def run_explainability(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    results_dir: str = "results",
):
    """Run full explainability suite: SHAP + LIME."""
    print("\n[explain] ── Explainability Analysis ──────────────────────────────")
    shap_values = run_shap_analysis(model, X_train, X_test, feature_names, results_dir)
    run_lime_analysis(model, X_train, X_test, y_test, feature_names, results_dir)
    print("[explain] All explainability outputs saved to results/")
    return shap_values
