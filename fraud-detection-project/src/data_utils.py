"""
Data loading, scaling, and splitting utilities for the fraud
detection project.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path="data/creditcard.csv"):
    """Load the Kaggle credit card fraud dataset."""
    df = pd.read_csv(path)
    return df


def basic_summary(df):
    """Print a quick imbalance / shape summary."""
    n_total = len(df)
    n_fraud = df["Class"].sum()
    n_normal = n_total - n_fraud
    print(f"Total transactions: {n_total}")
    print(f"Fraudulent: {n_fraud} ({100 * n_fraud / n_total:.3f}%)")
    print(f"Normal: {n_normal} ({100 * n_normal / n_total:.3f}%)")
    return {"total": n_total, "fraud": n_fraud, "normal": n_normal}


def prepare_features(df):
    """
    Scale 'Amount' and 'Time' (V1-V28 are already PCA-scaled).
    Returns X, y.
    """
    df = df.copy()
    scaler = StandardScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
    df = df.drop(columns=["Amount", "Time"])

    y = df["Class"]
    X = df.drop(columns=["Class"])
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Stratified train/test split — stratification matters here since
    fraud is such a small fraction of the data.
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
