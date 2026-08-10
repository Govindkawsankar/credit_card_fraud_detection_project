# 🔍 Credit Card Fraud Detection: End-to-End Imbalanced Classification & Deployment

> [!NOTE]
> ### 📌 Executive Overview
> This repository presents a comprehensive, production-grade comparative study of class-imbalance handling techniques for detecting credit card fraud. Built from the ground up, the project spans exploratory data analysis, cost-sensitive learning, synthetic oversampling, model interpretability (SHAP), and end-to-end MLOps deployment via a FastAPI REST endpoint and an interactive Streamlit web dashboard.
>
> [![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
> [![XGBoost](https://img.shields.io/badge/XGBoost-v1.7%2B-red.svg?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
> [![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
> [![Streamlit](https://img.shields.io/badge/Streamlit-1.22%2B-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
> [![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br>

> [!IMPORTANT]
> ### ⚡ Critical Problem & Key Impact (TL;DR)
> * **The Core Problem:** In standard fraud datasets (0.173% positive class), a naive classification model predicting 100% legitimate transactions achieves **99.83% raw accuracy** while failing to catch a single fraudulent transaction. 
> * **The Solution:** By replacing standard accuracy with **PR-AUC (Average Precision)** optimization and applying **Cost-Sensitive Class-Weighted XGBoost**, fraud detection recall increases from **64.3% to 84.7%**, catching **+20.4% more fraud cases** without inflating false positives.
>
> | Baseline Model (Naive Logistic Regression) | Champion Model (Class-Weighted XGBoost) | Total Improvement |
> | :--- | :--- | :--- |
> | ❌ Fraud Recall: **64.3%** (Misses 1 in 3 frauds) | ✅ Fraud Recall: **84.7%** (Catches 6 out of 7 frauds) | **+20.4% Fraud Catch Rate** |
> | ❌ Precision-Recall AUC: **0.744** | ✅ Precision-Recall AUC: **0.877** | **+0.133 PR-AUC Score** |
> | ❌ Static Offline Notebook | ✅ Deployed API + Interactive Dashboard | **Production-Ready Pipeline** |

<br>

> [!TIP]
> ### 📊 Complete Experimental Results & Performance Matrix
>
> All models were rigorously evaluated on the **Kaggle Credit Card Fraud dataset** containing **284,807 real European cardholder transactions** with extreme class imbalance (**492 fraudulent vs. 284,315 legitimate transactions**).
>
> | Model | Strategy Type | Recall (Sensitivity) | Precision (PPV) | PR-AUC (Average Precision) | ROC-AUC | Primary Advantage / Trade-off |
> | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
> | **Logistic Regression** | Baseline (Raw Imbalanced Data) | 64.3% | 82.9% | 0.744 | 0.921 | High speed, but misses 35.7% of fraud due to majority class bias |
> | **SMOTE + Random Forest** | Oversampling Minority Class | 81.6% | 82.5% | 0.868 | 0.965 | Effective, but synthetic generation increases training compute |
> | **Class-Weighted Random Forest** | Cost-Sensitive Learning | 80.6% | **91.9%** | 0.865 | 0.962 | Extremely low false positive rate; high precision for financial alerts |
> | **XGBoost (Class-Weighted)** ⭐ | **Cost-Sensitive Gradient Boosting** | **84.7%** | 87.4% | **0.877** | **0.978** | **Best overall balance; stable 5-fold CV (mean PR-AUC 0.846 ± 0.018)** |
> | **Isolation Forest** | Unsupervised Anomaly Detection | 32.7% | 30.8% | 0.192 | 0.684 | Poor performance; statistical outliers do not equal fraudulent intent |
>
> #### 📈 Precision-Recall Curve Comparison Visual
>
> Precision-Recall (PR) curves are mathematically superior to ROC curves under extreme class imbalance because PR curves focus strictly on the minority class rather than being diluted by true negatives.
>
> <p align="center">
>   <img width="919" height="817" alt="pr_curve_comparison" src="https://github.com/user-attachments/assets/600c1d8b-9a0e-4a97-a418-669bb6ea7978" />

> </p>

<br>

> [!NOTE]
> ### 💡 Core Research Insights & Key Findings
>
> 1. **Accuracy is a Dangerous Metric:** Evaluating heavily imbalanced datasets with raw accuracy masks total model failure. PR-AUC and Recall at high precision thresholds must serve as the primary evaluation benchmarks.
> 2. **Cost-Sensitive Boosting Beats Resampling:** Utilizing `scale_pos_weight` directly in XGBoost outperforms synthetic data generation (SMOTE) in both speed and overall PR-AUC score ($0.877$ vs $0.868$), avoiding boundary artifact risks.
> 3. **Supervised Learning is Essential:** Unsupervised Isolation Forest failed significantly ($PR-AUC = 0.192$). Fraud transactions do not exist as isolated geometric outliers; they form subtle non-linear statistical patterns requiring supervised signal extraction.
> 4. **Explainability Overcomes Anonymization:** Even though features $V1$ through $V28$ are anonymized via Principal Component Analysis (PCA), SHAP feature attribution reveals clear mathematical dependencies driving risk scores.

<br>

> [!IMPORTANT]
> ### 📄 Deep Dive: Anonymized Features & SHAP Explainability
>
> * **Dataset Privacy:** The dataset retains only `Time` and `Amount` in their original units. Features $V1$ to $V28$ are continuous values derived from PCA transformation to maintain cardholder confidentiality.
> * **Model Transparency (SHAP):** TreeExplainer is embedded into the inference pipeline to convert black-box gradient boosting decisions into readable feature contribution scores.
> * **Key Discriminator Features:**
>   * **$V14$, $V4$, $V11$, $V12$:** Derived PCA components exhibiting the strongest correlation with fraudulent transaction vectors.
>   * **Transaction Amount:** High dollar amounts combined with negative variance in $V14$ drastically inflate the computed fraud risk score.

<br>

> [!TIP]
> ### 🏗️ End-to-End System Architecture & Data Flow
>
> ```text
> ┌─────────────────────────────────────────────────────────────────────────────────────────┐
> │                                1. DATA PROCESSING PIPELINE                              │
> │  ┌───────────────────────┐      ┌─────────────────────────┐      ┌───────────────────┐  │
> │  │ Kaggle Fraud Dataset  │ ───> │ RobustScaler / Splitting│ ───> │ 5-Fold Stratified │  │
> │  │ (284,807 Transactions)│      │  (Amount & Time Scaled) │      │ Cross-Validation  │  │
> │  └───────────────────────┘      └─────────────────────────┘      └─────────┬─────────┘  │
> └────────────────────────────────────────────────────────────────────────────┼────────────┘
>                                                                              │
> ┌────────────────────────────────────────────────────────────────────────────┼────────────┐
> │                                2. MODELING & EXPLAINABILITY INTERFACE      │
> │  ┌───────────────────────┐      ┌─────────────────────────┐      ┌─────────▼─────────┐  │
> │  │   SMOTE / Resampling  │      │  Cost-Sensitive Weights │ ───> │  Class-Weighted   │  │
> │  │      Experiments      │      │    (scale_pos_weight)   │      │  XGBoost Engine   │  │
> │  └───────────────────────┘      └─────────────────────────┘      └─────────┬─────────┘  │
> │                                                                            │            │
> │                                                                 ┌──────────┴─────────┐  │
> │                                                                 │ SHAP TreeExplainer │  │
> │                                                                 │  (Feature Attribution)│
> │                                                                 └──────────┬─────────┘  │
> └────────────────────────────────────────────────────────────────────────────┼────────────┘
>                                                                              │
> ┌────────────────────────────────────────────────────────────────────────────┼────────────┐
> │                                3. DEPLOYMENT & INFERENCE LAYER             │
> │                                  ┌─────────────────────────────────────────┴─────────┐  │
> │                                  ▼                                                   ▼  │
> │                      ┌──────────────────────────┐                       ┌──────────────┐│
> │                      │   FastAPI REST Engine    │                       │ Streamlit    ││
> │                      │  (JSON /predict API)     │                       │ Web Dashboard││
> │                      └──────────────────────────┘                       └──────────────┘│
> └─────────────────────────────────────────────────────────────────────────────────────────┘
> ```

<br>

> [!NOTE]
> ### 🗂️ Detailed Repository File Structure
>
> ```text
> fraud-detection-project/
> ├── notebooks/
> │   └── 01_eda_and_baseline.ipynb   # Comprehensive EDA, feature scaling, SMOTE & XGBoost training
> ├── src/
> │   ├── data_utils.py                # Raw data loader, train/test stratified splitters, RobustScaler
> │   ├── resampling.py                # Resampling helpers (SMOTE, random undersampling, class weights)
> │   └── evaluate.py                  # Evaluation suite: PR-AUC, Confusion Matrix, ROC-AUC plotting
> ├── papers/
> │   └── reading_list.md              # Academic notes on imbalanced classification & fraud detection
> ├── results/
> │   ├── pr_curve_comparison.png      # High-resolution comparative Precision-Recall plot
> │   └── xgb_fraud_model.pkl          # Serialized production XGBoost model artifact
> ├── api.py                           # Production FastAPI web server with Pydantic schemas & /predict endpoint
> ├── app.py                           # Interactive Streamlit frontend featuring live inference & SHAP plots
> ├── requirements.txt                 # Exact pinned dependencies for production replication
> └── README.md                        # Master repository documentation
> ```

<br>

> [!TIP]
> ### 🧪 Methodology & Algorithmic Strategy
>
> 1. **Data Preprocessing & Scaling:**
>    * Scaled non-PCA variables (`Amount` and `Time`) using `RobustScaler` to eliminate extreme outlier skewness.
>    * Performed 80/20 Stratified Train-Test Split to preserve class proportions across splits.
> 2. **Baseline Formulation:**
>    * Established a benchmark with plain Logistic Regression to measure raw imbalance degradation.
> 3. **Synthetic Resampling (SMOTE):**
>    * Synthesized minority class samples in feature space paired with Random Forest classifiers.
> 4. **Cost-Sensitive Learning:**
>    * Applied class weighting ($scale\_pos\_weight = \frac{N_{negative}}{N_{positive}}$) in Random Forest and XGBoost to penalize misclassified fraud cases.
> 5. **Unsupervised Outlier Detection:**
>    * Evaluated Isolation Forest with variable contamination rates as an anomaly detection baseline.
> 6. **Hyperparameter Tuning & Cross-Validation:**
>    * Conducted 5-Fold Stratified Cross-Validation combined with `RandomizedSearchCV` for optimal XGBoost depth, learning rate, and regularizers.

<br>

> [!WARNING]
> ### 🚀 Step-by-Step Installation & Execution Guide
>
> #### 1. Repository Setup & Virtual Environment
> ```bash
> # Clone repository
> git clone [https://github.com/GovindKawsankar/credit_card_fraud_detection_project.git](https://github.com/GovindKawsankar/credit_card_fraud_detection_project.git)
> cd credit_card_fraud_detection_project/fraud-detection-project
>
> # Create and activate virtual environment
> python -m venv venv
> source venv/bin/activate        # On Windows use: venv\Scripts\activate
>
> # Install dependencies
> pip install --upgrade pip
> pip install -r requirements.txt
> ```
>
> #### 2. Dataset Acquisition
> 1. Download `creditcard.csv` directly from [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
> 2. Create a `data/` directory in the project root and move `creditcard.csv` inside:
>    ```bash
>    mkdir data
>    mv /path/to/downloaded/creditcard.csv data/
>    ```
>
> #### 3. Run Training & Experimentation Notebook
> ```bash
> jupyter notebook notebooks/01_eda_and_baseline.ipynb
> ```
>
> #### 4. Launch Interactive Web Dashboard
> ```bash
> streamlit run app.py
> ```
> *Access the dashboard at `http://localhost:8501` to test sample transactions and view dynamic SHAP explanations.*
>
> #### 5. Deploy & Test REST API
> ```bash
> uvicorn api:app --reload --host 0.0.0.0 --port 8000
> ```
> *Open interactive Swagger API documentation at `http://127.0.0.1:8000/docs`.*

<br>

> [!NOTE]
> ### 📡 REST API Reference (`api.py`)
>
> #### **POST** `/predict`
> Accepts transaction feature vectors ($Time, V1-V28, Amount$) and returns fraud likelihood probability alongside binary classification.
>
> **Sample JSON Request Payload:**
> ```json
> {
>   "Time": 406.0,
>   "V1": -2.312226542,
>   "V2": 1.951992011,
>   "V3": -1.609850732,
>   "V4": 3.997905588,
>   "V5": -0.522187865,
>   "V6": -1.426545319,
>   "V7": -2.537387306,
>   "V8": 1.391657248,
>   "V9": -2.770089277,
>   "V10": -2.772272144,
>   "V11": 3.202033207,
>   "V12": -2.899907388,
>   "V13": -0.595221881,
>   "V14": -4.289253782,
>   "V15": 0.38972412,
>   "V16": -1.140747179,
>   "V17": -2.830055675,
>   "V18": -0.016822468,
>   "V19": 0.416955705,
>   "V20": 0.126910559,
>   "V21": 0.51723237,
>   "V22": -0.035049369,
>   "V23": -0.465211076,
>   "V24": 0.320198199,
>   "V25": 0.044519167,
>   "V26": 0.177839798,
>   "V27": 0.261145002,
>   "V28": -0.143275875,
>   "Amount": 0.00
> }
> ```
>
> **Sample Response:**
> ```json
> {
>   "is_fraud": true,
>   "fraud_probability": 0.9412,
>   "risk_level": "HIGH_RISK",
>   "model_version": "1.0.0-xgb"
> }
> ```

<br>

> [!TIP]
> ### 🛠️ Technology Stack
>
> * **Core Language & Math:** Python 3.9+ · NumPy · pandas · SciPy
> * **Machine Learning Engine:** XGBoost · scikit-learn · imbalanced-learn (SMOTE)
> * **Explainability & Analytics:** SHAP (SHapley Additive exPlanations) · Matplotlib · Seaborn
> * **Deployment & Frontend:** FastAPI · Uvicorn · Pydantic · Streamlit
> * **Development Tools:** Jupyter Notebooks · Git · IEEE Formatting Guidelines

<br>

> [!CAUTION]
> ### 👤 Author & Research Citation
>
> **Govind Kawsankar**  
> *Department of Instrumentation and Control Engineering*  
> *Visharma Institute of Technology (VIT), Pune, India*  
>
> * **Academic Note:** This repository accompanies a detailed research write-up (IEEE format) detailing cost-sensitive optimization under high-dimensional PCA transformations.
> * **License:** Distributed under the MIT License. Data provided via Kaggle under public research terms.
