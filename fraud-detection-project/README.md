# 🔍 Credit Card Fraud Detection

A comparative study of class-imbalance handling techniques for credit card fraud detection, built end-to-end: from experimentation and research writing, to a deployed REST API and interactive web app.

> **TL;DR:** A naive model catches only 64% of fraud. Handling class imbalance properly (class-weighted XGBoost) catches **85%** — with an explainable, deployable pipeline to back it up.

---

## 📊 Results

Five modeling approaches were trained and evaluated on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 0.173% fraudulent).

| Model | Recall | Precision | PR-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 64.3% | 82.9% | 0.744 |
| SMOTE + Random Forest | 81.6% | 82.5% | 0.868 |
| Class-Weighted Random Forest | 80.6% | 91.9% | 0.850 |
| **XGBoost (class-weighted)** ⭐ | **84.7%** | **87.4%** | **0.877** |
| Isolation Forest (unsupervised) | 32.7% | 30.8% | 0.192 |

**Key findings:**
- Naive classification misses over a third of real fraud cases despite 99.9% accuracy — accuracy is the wrong metric under extreme imbalance.
- Class-weighted **XGBoost** is the best overall performer, confirmed stable via **5-fold cross-validation** (mean PR-AUC 0.846 ± 0.018).
- **Unsupervised anomaly detection performs poorly** (PR-AUC 0.192) — fraud in this dataset isn't a clean statistical outlier, so supervised learning has a real advantage.
- **SHAP analysis** shows individual predictions are explainable even with anonymized (PCA-transformed) features.

![PR Curve Comparison](<img width="919" height="817" alt="pr_curve_comparison" src="https://github.com/user-attachments/assets/66b95c1f-e3e0-4413-a138-99d60d739f35" />

)

---

## 🗂️ Project Structure

```
fraud-detection-project/
├── notebooks/
│   └── 01_eda_and_baseline.ipynb   # Full experimentation pipeline
├── src/
│   ├── data_utils.py                # Loading, scaling, splitting
│   ├── resampling.py                # SMOTE / undersampling helpers
│   └── evaluate.py                  # Metrics, PR-curve plotting
├── papers/
│   └── reading_list.md              # Related-work notes
├── results/
│   ├── pr_curve_comparison.png
│   └── xgb_fraud_model.pkl          # Saved best model
├── api.py                           # FastAPI /predict endpoint
├── app.py                           # Streamlit web app
└── requirements.txt
```

---

## 🧪 Methodology

1. **Baseline** — Logistic Regression on raw imbalanced data
2. **Resampling** — SMOTE oversampling + Random Forest
3. **Cost-sensitive learning** — Class-weighted Random Forest & XGBoost
4. **Anomaly detection** — Isolation Forest (unsupervised)
5. **Robustness checks** — 5-fold stratified cross-validation + randomized hyperparameter search
6. **Explainability** — SHAP (TreeExplainer) for global and per-prediction feature attribution

Full write-up (IEEE format) available in the repo, covering related work, methodology, results, and discussion in detail.

---

## 🚀 Getting Started

### 1. Clone and install
```bash
git clone https://github.com/GovindKawsankar/credit_card_fraud_detection_project.git
cd credit_card_fraud_detection_project/fraud-detection-project
pip install -r requirements.txt
```

### 2. Get the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`.

### 3. Run the notebook
```bash
jupyter notebook notebooks/01_eda_and_baseline.ipynb
```

### 4. Try the web app
```bash
streamlit run app.py
```
Load a real fraud or normal transaction from the test set and see the model's prediction, with a SHAP explanation of *why*.

### 5. Or use the API
```bash
uvicorn api:app --reload
```
Visit `http://127.0.0.1:8000/docs` for an interactive API tester.

---

## 🛠️ Tech Stack

`Python` · `scikit-learn` · `XGBoost` · `imbalanced-learn` · `SHAP` · `pandas` / `numpy` · `FastAPI` · `Streamlit` · `matplotlib` / `seaborn`

---

## 📄 About the Data

Features `V1`–`V28` are PCA-anonymized transaction attributes (protecting cardholder privacy); `Amount` and `Time` are the only original fields retained. This means the model learns statistical fraud patterns without ever "knowing" what a real transaction looked like — a deliberate privacy/interpretability trade-off discussed further in the accompanying paper.

---

## 👤 Author

**Govind Kawsankar**
Department of Instrumentation and Control Engineering, Vishwakarma Institute of Technology, Pune

---

## 📜 License

This project uses the publicly available Kaggle Credit Card Fraud dataset for educational/research purposes.
