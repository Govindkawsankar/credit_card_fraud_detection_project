"""
Fraud Detection Web App
Run with: streamlit run app.py
"""
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import random
import os
   BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# PAGE CONFIG — sets the browser tab title/icon and page width
# ============================================================
st.set_page_config(page_title="Fraud Detection", page_icon="🔍", layout="wide")

# ============================================================
# LOAD MODEL + DATA (cached so this runs once, not on every click)
# ============================================================
@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE_DIR, "results", "xgb_fraud_model.pkl"))

@st.cache_data
def load_test_data():
    X_test = pd.read_csv(os.path.join(BASE_DIR, "results", "X_test_sample.csv"), index_col=0)
    y_test =  pd.read_csv(os.path.join(BASE_DIR, "results", "y_test_sample.csv"), index_col=0)["Class"]
    return X_test, y_test

model = load_model()
explainer = shap.TreeExplainer(model)
X_test, y_test = load_test_data()

feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount_scaled", "Time_scaled"]

# Make sure every input field has a starting value in session state
for feature in feature_names:
    if feature not in st.session_state:
        st.session_state[feature] = 0.0

fraud_examples = y_test[y_test == 1].index.tolist()
normal_examples = y_test[y_test == 0].index.tolist()

# ============================================================
# SIDEBAR — background info, always visible, doesn't clutter main area
# ============================================================
with st.sidebar:
    st.header("ℹ️ About this project")
    st.write(
        "This app detects credit card fraud using an XGBoost model trained "
        "on the [Kaggle Credit Card Fraud dataset]"
        "(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)."
    )

    st.subheader("What are V1–V28?")
    st.write(
        "The original transaction data (merchant, location, device, etc.) "
        "contains sensitive personal information, so it can't be shared "
        "publicly. Instead, the dataset creators applied a technique called "
        "**PCA (Principal Component Analysis)**, which mathematically "
        "transforms the real features into 28 abstract numbers (V1–V28) "
        "that preserve the underlying *patterns* without revealing what "
        "the original fields were.\n\n"
        "In plain terms: the model can still learn 'this combination of "
        "values usually means fraud,' but no one — not even us — can trace "
        "V14 back to 'this was a $2,000 purchase at 3am in another country.'"
    )

    st.subheader("Model performance")
    st.metric("Fraud Recall", "84.7%", help="% of actual fraud cases correctly caught")
    st.metric("Fraud Precision", "87.4%", help="% of fraud alerts that were actually fraud")
    st.metric("PR-AUC", "0.877", help="Overall ranking quality across all thresholds")

    st.caption(
        f"Test set: {len(X_test):,} transactions "
        f"({len(fraud_examples)} fraud, {len(normal_examples)} normal)"
    )

# ============================================================
# MAIN PAGE HEADER
# ============================================================
st.title("🔍 Credit Card Fraud Detector")
st.write(
    "Enter a transaction below (or load a real one) to see whether the "
    "model flags it as fraudulent, and *why*."
)

st.info(
    "⚠️ **Important:** The V1–V28 fields below are anonymized — they don't "
    "correspond to real-world amounts, locations, or merchants, so typing "
    "in your own numbers won't give a meaningful result. Use the tools "
    "below to load **real transactions** from the dataset instead. "
    "See the sidebar for more on why the data looks this way."
)

# ============================================================
# EXAMPLE SELECTOR — dropdowns + random button, using real test data
# ============================================================
st.subheader("Step 1: Choose a real transaction to test")

tab1, tab2, tab3 = st.tabs(["🔴 Known Fraud Cases", "🟢 Known Normal Cases", "🎲 Random"])

with tab1:
    st.write(f"Choose from {len(fraud_examples)} real fraud cases in the test set:")
    selected_fraud_idx = st.selectbox(
        "Transaction ID", options=fraud_examples, key="fraud_select",
        label_visibility="collapsed"
    )
    if st.button("Load this fraud case", use_container_width=True):
        row = X_test.loc[selected_fraud_idx]
        for feature in feature_names:
            st.session_state[feature] = float(row[feature])
        st.rerun()

with tab2:
    st.write(f"Choose from {len(normal_examples)} real normal transactions in the test set:")
    selected_normal_idx = st.selectbox(
        "Transaction ID", options=normal_examples, key="normal_select",
        label_visibility="collapsed"
    )
    if st.button("Load this normal case", use_container_width=True):
        row = X_test.loc[selected_normal_idx]
        for feature in feature_names:
            st.session_state[feature] = float(row[feature])
        st.rerun()

with tab3:
    st.write("Grab any random transaction from the full test set — fraud or normal:")
    if st.button("🎲 Load a random transaction", use_container_width=True):
        random_idx = random.choice(fraud_examples + normal_examples)
        row = X_test.loc[random_idx]
        for feature in feature_names:
            st.session_state[feature] = float(row[feature])
        st.session_state["_last_random_actual"] = (
            "FRAUD" if random_idx in fraud_examples else "Normal"
        )
        st.rerun()
    if "_last_random_actual" in st.session_state:
        st.caption(f"Loaded transaction's true label: **{st.session_state['_last_random_actual']}** (hidden from the model — let's see if it guesses right)")

st.divider()

# ============================================================
# MANUAL / VIEW FORM — shows current values, collapsed by default
# ============================================================
st.subheader("Step 2: Review the transaction's features")

with st.expander("View / edit the 30 feature values", expanded=False):
    with st.form("transaction_form"):
        cols = st.columns(4)
        for i, feature in enumerate(feature_names):
            with cols[i % 4]:
                st.number_input(feature, format="%.6f", key=feature)
        submitted = st.form_submit_button("🔍 Check This Transaction", type="primary", use_container_width=True)

# A standalone check button outside the expander too, for convenience
if not submitted:
    submitted = st.button("🔍 Check This Transaction", type="primary", use_container_width=True)

# ============================================================
# PREDICTION + EXPLANATION
# ============================================================
if submitted:
    features = np.array([[st.session_state[f] for f in feature_names]])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    st.divider()
    st.subheader("Step 3: Result")

    if prediction == 1:
        st.error(f"⚠️ **FLAGGED AS FRAUD** — model confidence: {probability:.1%}")
    else:
        st.success(f"✅ **Looks normal** — fraud probability: {probability:.1%}")

    st.progress(float(probability), text=f"Fraud probability: {probability:.1%}")

    st.subheader("Why did the model decide this?")
    st.write(
        "The chart below shows which features pushed this specific prediction "
        "toward **fraud** (red bars) or **normal** (blue bars), and by how much. "
        "Longer bars = stronger influence on this one decision."
    )

    input_df = pd.DataFrame(features, columns=feature_names)
    shap_values = explainer.shap_values(input_df)

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value,
        shap_values[0],
        feature_names=feature_names,
        max_display=10,
        show=False
    )
    st.pyplot(fig)
    plt.close(fig)
