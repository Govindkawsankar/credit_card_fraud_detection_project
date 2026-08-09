"""
Fraud Detection API
Run with: python -m uvicorn api:app --reload
Then visit: http://127.0.0.1:8000/docs for an interactive test page
"""
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Fraud Detection API")

model = joblib.load("results/xgb_fraud_model.pkl")

class Transaction(BaseModel):
    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount_scaled: float
    Time_scaled: float

@app.get("/")
def root():
    return {"message": "Fraud Detection API is running. POST to /predict."}

@app.post("/predict")
def predict(transaction: Transaction):
    features = np.array([[getattr(transaction, f) for f in transaction.model_fields]])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "is_fraud": bool(prediction),
        "fraud_probability": round(float(probability), 4)
    }