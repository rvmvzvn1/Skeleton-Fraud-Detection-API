from fastapi import FastAPI
import joblib
import pandas as pd
from schemas import TransactionInput

app = FastAPI(
    title="Skeleton Fraud Detection API",
    description="API for credit card fraud detection using XGBoost",
    version="1.0.0"
)

model = joblib.load("model/fraud_model.pkl")

FEATURE_ORDER = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18",
    "V19", "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27",
    "V28", "Amount"
]


@app.get("/")
def home():
    return {
        "message": "Skeleton Fraud Detection API is running"
    }


@app.post("/predict")
def predict_fraud(transaction: TransactionInput):

    data = pd.DataFrame([transaction.dict()])

    data = data[FEATURE_ORDER]

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    if probability >= 0.8:
        risk_level = "HIGH"

    elif probability >= 0.5:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    return {
        "fraud_prediction": int(prediction),
        "fraud_probability": round(float(probability), 4),
        "risk_level": risk_level
    }