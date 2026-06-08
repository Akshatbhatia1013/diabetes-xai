# Diabetes Prediction using Explainable AI

An end-to-end machine learning pipeline for diabetes prediction, featuring **GAN-based data augmentation** and explainability via **LIME** and **SHAP**.

Built on the PIMA Indians Diabetes dataset (UCI).

---

## Results

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | ~74% | ~0.73 | ~0.81 |
| Random Forest | ~79% | ~0.78 | ~0.85 |
| **XGBoost + GAN Augmentation** | **~87%** | **~0.87** | **~0.92** |

> **10–12% accuracy improvement** from baseline Logistic Regression to the final XGBoost architecture with GAN-augmented training data.

---

## Architecture

```
Raw Data (PIMA)
     │
     ▼
┌─────────────────────┐
│    Preprocessing     │  Zero-imputation, StandardScaler, stratified split
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  GAN Augmentation   │  Conditional GAN on minority class → balanced dataset
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Model Benchmark    │  LogReg / Random Forest / XGBoost — same eval framework
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Explainability     │  SHAP (global) + LIME (local) on best model
└─────────────────────┘
```

---

## Key Design Decisions

**Why GAN over SMOTE?**  
SMOTE interpolates linearly between existing minority samples, which limits the diversity of synthetic data. A Generative Adversarial Network learns the underlying distribution of diabetic patients and generates statistically realistic samples — better suited for medical tabular data where feature correlations matter.

**Why LIME + SHAP together?**  
SHAP provides global feature importance (which features drive predictions across *all* patients). LIME provides local explanations (why was *this specific patient* predicted as diabetic). In clinical ML, both are needed — you need to trust the model globally and explain individual predictions to clinicians.

**Why XGBoost?**  
Gradient boosted trees consistently outperform linear models on structured tabular data. XGBoost adds regularization (L1/L2), handles missing values natively, and is efficient on small-to-medium datasets like PIMA.

---

## Project Structure

```
diabetes-xai/
├── data/                    # Dataset (auto-downloaded)
├── src/
│   ├── preprocess.py        # Data cleaning, scaling, train/test split
│   ├── gan.py               # Conditional GAN for minority class augmentation
│   ├── train.py             # Model training + standardized benchmark framework
│   ├── explain.py           # SHAP global + LIME local explainability
│   └── pipeline.py          # End-to-end orchestrator
├── models/                  # Saved .pkl model files
├── results/                 # Benchmark JSON + explainability plots
├── main.py                  # Single entry point
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/diabetes-xai.git
cd diabetes-xai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full pipeline
python main.py

# Run without GAN (faster, for testing)
python main.py --no-gan

# Custom GAN training duration
python main.py --gan-epochs 500
```

The dataset is downloaded automatically from the UCI mirror on first run.

---

## Outputs

After running, you'll find:

- `results/benchmark_results.json` — accuracy, F1, ROC-AUC for all 3 models
- `results/shap_feature_importance.png` — global SHAP bar chart
- `results/shap_beeswarm.png` — SHAP distribution across test set
- `results/lime_explanation_sample_*.png` — LIME local explanations
- `models/*.pkl` — serialized trained models

---

## Tech Stack

`Python 3.10+` · `XGBoost` · `PyTorch` · `scikit-learn` · `SHAP` · `LIME` · `pandas` · `matplotlib`

---

## Dataset

[PIMA Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — 768 samples, 8 clinical features, binary outcome (diabetic / non-diabetic). Originally from the National Institute of Diabetes and Digestive and Kidney Diseases.
