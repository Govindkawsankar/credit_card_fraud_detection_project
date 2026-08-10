# 🔍 Credit Card Fraud Detection: End-to-End Imbalanced Classification

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-v1.7%2B-red.svg)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22%2B-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comparative study of class-imbalance handling techniques for credit card fraud detection. Built end-to-end: from exploratory analysis, resampling experiments, and hyperparameter tuning to an explainable model, deployed REST API, and interactive web dashboard.

> **⚡ TL;DR:** A naive baseline model misses over **35% of fraud cases**. Handling class imbalance properly using **Class-Weighted XGBoost** catches **84.7%** of fraud with an Average Precision (PR-AUC) of **0.877** — backed by an explainable and deployable pipeline.

---

## 📊 Results & Model Comparison

Evaluated on the Kaggle Credit Card Fraud dataset (**284,807 transactions, 0.173% fraudulent**).

| Model | Recall | Precision | PR-AUC (AP) | Strategy |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** *(Baseline)* | 64.3% | 82.9% | 0.744 | Raw imbalanced baseline |
| **SMOTE + Random Forest** | 81.6% | 82.5% | 0.868 | Synthetic Oversampling |
| **Class-Weighted Random Forest** | 80.6% | 91.9% | 0.865 | Cost-Sensitive Learning |
| **XGBoost (Class-Weighted)** ⭐ | **84.7%** | **87.4%** | **0.877** | Cost-Sensitive Boosting |
| **Isolation Forest** | 32.7% | 30.8% | 0.192 | Unsupervised Anomaly Detection |

### 📈 Precision-Recall Curve Comparison

The plot below compares the Precision-Recall performance across all five evaluated approaches, highlighting the superiority of **Class-Weighted XGBoost**:

<p align="center">
  <img src="results/pr_curve_comparison.png" alt="Precision-Recall Curves Model Comparison" width="750"/>
</p>

### 💡 Key Findings

* **Accuracy is misleading:** Naive accuracy (>99.9%) masks severe failure on the minority fraud class. **PR-AUC (Average Precision)** is the primary benchmark metric.
* **Cost-Sensitive XGBoost outperforms resampling:** Class-weighted XGBoost achieves the highest PR-AUC (**0.877**) and recall (**84.7%**), verified through 5-fold stratified cross-validation (mean PR-AUC $0.846 \pm 0.018$).
* **Unsupervised detection fails:** Isolation Forest performed poorly (PR-AUC 0.192) — fraud in this dataset isn't a simple statistical outlier, giving supervised learning a major advantage.
* **Explainability intact:** SHAP (TreeExplainer) analysis provides full transparency into model predictions despite PCA-anonymized features ($V1$–$V28$).

---

## 🏗️ Architecture & Workflow

```text
┌─────────────────┐    ┌──────────────────────┐    ┌─────────────────────────┐
│ Kaggle Dataset  │───>│ Resampling / Weights │───>│ Class-Weighted XGBoost  │
│ (284k Records)  │    │  (SMOTE vs Cost)     │    │   (5-Fold CV Tuning)    │
└─────────────────┘    └──────────────────────┘    └────────────┬────────────┘
                                                                │
                       ┌────────────────────────────────────────┴────────────────────────────────────────┐
                       ▼                                                                                 ▼
          ┌──────────────────────────┐                                                      ┌──────────────────────────┐
          │    FastAPI REST Server   │                                                      │  Streamlit Web Dashboard │
          │   (/predict Endpoint)    │                                                      │  (Interactive & SHAP)    │
          └──────────────────────────┘                                                      └──────────────────────────┘




