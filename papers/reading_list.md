# Related Work — Reading List

Read these and write a 2-4 sentence summary of each under "Notes" before
you start writing your Related Work section. Focus on: what method did
they use, what dataset, what was their headline result, and what's
different about your project.

## Core papers on class imbalance in fraud detection

1. **Ahmad, H. et al. (2023)** — "Class balancing framework for credit
   card fraud detection based on clustering and similarity-based
   selection (SBS)" — *International Journal of Information Technology*
   - Proposes a clustering + similarity-based sampling framework as an
     alternative to random undersampling.
   - Notes:

2. **Enhancing credit card fraud detection using traditional and deep
   learning models with class imbalance mitigation** (PMC, 2024/2025)
   - Compares Logistic Regression, Decision Tree, Random Forest with
     SMOTE, plus a deep learning model using focal loss.
   - Notes:

3. **Credit Card Fraud Detection Using Machine Learning with Handling
   Financial Imbalanced Dataset** (Springer, 2023)
   - Compares class-weighting, SMOTE, and undersampling across LR,
     Random Forest, Decision Tree, SVM, Naive Bayes.
   - Notes:

4. **Unbalanced Credit Card Fraud Detection Data: A Machine
   Learning-Oriented Comparative Study of Balancing Techniques**
   (ScienceDirect / Procedia CS, 2023)
   - Direct comparison of balancing techniques on the same dataset
     you're likely to use — good benchmark reference.
   - Notes:

5. **Machine Learning-Based Cyber Fraud Detection: A Comparative Study
   of Resampling Methods for Imbalanced Credit Card Data** (MDPI, 2026)
   - Compares DT, RF, LR, SVM, KNN, XGBoost, CatBoost against Tomek
     Link, SMOTE, ENN, and combinations. Emphasizes precision-recall
     analysis over accuracy — very relevant to your research question.
   - Notes:

6. **Detecting Frauds and Payment Defaults on Credit Card Data
   Inherited With Imbalanced Class Distribution and Overlapping Class
   Problems: A Systematic Review** (IEEE Access, 2024)
   - Systematic review — useful for a broad view of the field and for
     citing "prior surveys" in your intro.
   - Notes:

## How to use these
- Don't just summarize — note where they agree/disagree, and where
  your project's comparison (baseline vs SMOTE vs cost-sensitive vs
  anomaly detection, evaluated on PR-AUC) fills a gap or replicates
  their setup.
- Search Google Scholar / arXiv for 1-2 more papers specifically on
  **Isolation Forest** or **autoencoder-based fraud detection** to
  support the anomaly-detection branch of your comparison.
