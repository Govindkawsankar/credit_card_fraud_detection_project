# 🔍 Credit Card Fraud Detection

> ### 📌 Project Overview
> A comparative study of class-imbalance handling techniques for credit card fraud detection. Built end-to-end: from exploratory analysis, resampling experiments, and hyperparameter tuning to an explainable model, deployed REST API, and interactive web dashboard.
>
> [![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
> [![XGBoost](https://img.shields.io/badge/XGBoost-v1.7%2B-red.svg)](https://xgboost.readthedocs.io/)
> [![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688.svg)](https://fastapi.tiangolo.com/)
> [![Streamlit](https://img.shields.io/badge/Streamlit-1.22%2B-FF4B4B.svg)](https://streamlit.io/)
> [![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br>

> [!IMPORTANT]
> ### ⚡ Quick Takeaway / TL;DR
> A naive baseline model misses over **35% of fraud cases**. Handling class imbalance properly using **Class-Weighted XGBoost** catches **84.7%** of fraud with an Average Precision (PR-AUC) of **0.877** — backed by an explainable and deployable pipeline.

<br>

> ### 📊 Results & Model Comparison
> Evaluated on the Kaggle Credit Card Fraud dataset (**284,807 transactions, 0.173% fraudulent**).
>
> | Model | Recall | Precision | PR-AUC (AP) | Strategy |
> | :--- | :---: | :---: | :---: | :--- |
> | **Logistic Regression** *(Baseline)* | 64.3% | 82.9% | 0.744 | Raw imbalanced baseline |
> | **SMOTE + Random Forest** | 81.6% | 82.5% | 0.868 | Synthetic Oversampling |
> | **Class-Weighted Random Forest** | 80.6% | 91.9% | 0.865 | Cost-Sensitive Learning |
> | **XGBoost (Class-Weighted)** ⭐ | **84.7%** | **87.4%** | **0.877** | Cost-Sensitive Boosting |
> | **Isolation Forest** | 32.7% | 30.8% | 0.192 | Unsupervised Anomaly Detection |

<br>

> ### 📈 Precision-Recall Curve Visual
> <p align="center">
>   <img src="results/pr_curve_comparison.png" alt="Precision-Recall Curves Model Comparison" width="750"/>
> </p>

<br>

> ### 💡 Key Findings
> * **Accuracy is misleading:** Naive accuracy (>99.9%) masks severe failure on the minority fraud class. **PR-AUC (Average Precision)** is the primary benchmark metric.
> * **Cost-Sensitive XGBoost outperforms resampling:** Class-weighted XGBoost achieves the highest PR-AUC (**0.877**) and recall (**84.7%**), verified through 5-fold stratified cross-validation (mean PR-AUC 0.846 ± 0.018).
> * **Unsupervised detection fails:** Isolation Forest performed poorly (PR-AUC 0.192) — fraud in this dataset isn't a simple statistical outlier, giving supervised learning a major advantage.
> * **Explainability intact:** SHAP (TreeExplainer) analysis provides full transparency into model predictions despite PCA-anonymized features (V1–V28).

<br>

> ### 🏗️ Architecture & Workflow
> ```text
> ┌─────────────────┐    ┌──────────────────────┐    ┌─────────────────────────┐
> │ Kaggle Dataset  │───>│ Resampling / Weights │───>│ Class-Weighted XGBoost  │
> │ (284k Records)  │    │  (SMOTE vs Cost)     │    │   (5-Fold CV Tuning)    │
> └─────────────────┘    └──────────────────────┘    └────────────┬────────────┘
>                                                                 │
>                        ┌────────────────────────────────────────┴────────────────────────────────────────┐
>                        ▼                                                                                 ▼
>           ┌──────────────────────────┐                                                      ┌──────────────────────────┐
>           │    FastAPI REST Server   │                                                      │  Streamlit Web Dashboard │
>           │   (/predict Endpoint)    │                                                      │  (Interactive & SHAP)    │
>           └──────────────────────────┘                                                      └──────────────────────────┘
> ```

<br>

> ### 🗂️ Project Structure
> ```text
> fraud-detection-project/
> ├── notebooks/
> │   └── 01_eda_and_baseline.ipynb   # Complete experimentation & model research pipeline
> ├── src/
> │   ├── data_utils.py                # Data loading, scaling, and train-test splits
> │   ├── resampling.py                # SMOTE, undersampling, and weight utilities
> │   └── evaluate.py                  # Metrics evaluation and PR-curve generation
> ├── papers/
> │   └── reading_list.md              # Research notes and literature reviews
> ├── results/
> │   ├── pr_curve_comparison.png      # Precision-Recall curves plot
> │   └── xgb_fraud_model.pkl          # Saved XGBoost production model
> ├── api.py                           # Production FastAPI server (/predict endpoint)
> ├── app.py                           # Interactive Streamlit dashboard with SHAP
> └── requirements.txt                 # Python dependencies
> ```

<br>

> ### 🧪 Methodology
> 1. **Baseline Model:** Logistic Regression trained on raw, imbalanced data.
> 2. **Resampling:** SMOTE synthetic oversampling combined with Random Forest.
> 3. **Cost-Sensitive Learning:** Class-weighted Random Forest and XGBoost utilizing `scale_pos_weight`.
> 4. **Anomaly Detection:** Unsupervised Isolation Forest for benchmark comparison.
> 5. **Validation:** 5-fold stratified cross-validation paired with randomized hyperparameter search.
> 6. **Explainability:** SHAP (TreeExplainer) feature attribution for global and local decision explanations.

<br>

> ### 🚀 Getting Started
>
> **1. Clone & Install**
> ```bash
> git clone [https://github.com/GovindKawsankar/credit_card_fraud_detection_project.git](https://github.com/GovindKawsankar/credit_card_fraud_detection_project.git)
> cd credit_card_fraud_detection_project/fraud-detection-project
> pip install -r requirements.txt
> ```
>
> **2. Download Dataset**
> Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it inside the `data/` directory.
>
> **3. Run Experiments**
> ```bash
> jupyter notebook notebooks/01_eda_and_baseline.ipynb
> ```
>
> **4. Launch Web Dashboard**
> ```bash
> streamlit run app.py
> ```
> *Select a real fraud or normal transaction from the test set to view model predictions alongside live SHAP explanations.*
>
> **5. Run REST API**
> ```bash
> uvicorn api:app --reload
> ```
> *Interactive API documentation is accessible at `http://127.0.0.1:8000/docs`.*

<br>

> ### 🛠️ Tech Stack
> * **Machine Learning:** XGBoost · scikit-learn · imbalanced-learn
> * **Interpretability:** SHAP
> * **API & Web Deployment:** FastAPI · Streamlit · Uvicorn
> * **Data Processing & Plotting:** pandas · NumPy · Matplotlib · Seaborn

<br>

> ### 📄 About the Data
> Features V1–V28 are anonymized PCA-transformed variables protecting cardholder privacy; `Amount` and `Time` are original fields. The project proves statistical fraud patterns can be accurately detected and explained even on transformed features.

<br>

> ### 👤 Author & License
> **Author:** Govind Kawsankar  
> *Department of Instrumentation and Control Engineering, Vishwakarma Institute of Technology (VIT), Pune*  
>
> **License:** This project uses the publicly available Kaggle Credit Card Fraud dataset for research and educational purposes.
