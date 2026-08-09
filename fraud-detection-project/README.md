# Online Fraud Detection — Applied Research Project

## Research Question
How do different techniques for handling extreme class imbalance affect
credit card fraud detection performance, and which evaluation metric
actually reflects real-world usefulness?

## Motivation
Fraudulent transactions typically make up less than 0.5% of all transactions.
A model that predicts "not fraud" every single time achieves >99% accuracy
while being completely useless. This project investigates how different
modeling strategies handle this imbalance, and argues for evaluation
metrics that actually capture real-world performance.

## Dataset
**Kaggle Credit Card Fraud Detection dataset**
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- 284,807 transactions, 492 fraudulent (~0.17%)
- Features V1-V28 are PCA-anonymized; `Time`, `Amount`, `Class` (target) are raw
- Download the CSV and place it at `data/creditcard.csv` (not included here —
  Kaggle requires a free account to download)

## Project Structure
```
fraud-detection-project/
├── README.md
├── requirements.txt
├── data/                     # place creditcard.csv here
├── notebooks/
│   └── 01_eda_and_baseline.ipynb
├── src/
│   ├── data_utils.py         # loading, splitting, scaling
│   ├── resampling.py         # SMOTE, undersampling helpers
│   └── evaluate.py           # PR-AUC, confusion matrix, reporting
├── papers/
│   └── reading_list.md       # related work to read + summarize
└── results/                  # save plots, metrics tables here
```

## Planned Method Comparison
1. **Baseline** — Logistic Regression on raw imbalanced data
   (demonstrates why naive accuracy is misleading)
2. **Resampling** — SMOTE oversampling + Random Forest / XGBoost
3. **Cost-sensitive learning** — class-weighted models
4. **Anomaly detection framing** — Isolation Forest / Autoencoder
   (treats fraud as an outlier, not a class to classify)

## Evaluation Metrics
- Precision, Recall, F1 (per-class, focused on the fraud class)
- **Precision-Recall AUC** (more informative than ROC-AUC under
  extreme imbalance — explain why in the write-up)
- Confusion matrix at a chosen operating threshold

## Timeline (6-8 weeks)
- Weeks 1-2: Read related work, set up data pipeline, EDA
- Weeks 3-4: Implement baseline + resampling + cost-sensitive methods
- Weeks 5-6: Implement anomaly detection approach, run full experiments
- Weeks 7-8: Write up results as a short paper (see `papers/writeup_template.md`)

## Write-up Structure (paper-style)
Abstract → Introduction → Related Work → Dataset & Methodology →
Experiments & Results → Discussion → Conclusion
