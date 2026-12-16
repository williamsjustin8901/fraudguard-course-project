import hashlib
import hmac
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL_FEATURES = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
MODEL_PATH = Path(__file__).parent / "week1_baseline_model.joblib"
API_KEY_HASH = os.environ.get("API_KEY_HASH")

app = FastAPI(title="FraudGuard Scoring API")
model = joblib.load(MODEL_PATH)


class Transaction(BaseModel):
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float


def verify_api_key(x_api_key: str = Header(...)):
    if not API_KEY_HASH:
        # Fail closed: if the server was started without a key hash, reject everything
        raise HTTPException(status_code=500, detail="Server authentication is not configured")
    incoming_hash = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(incoming_hash, API_KEY_HASH):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(transaction: Transaction, _authorized: None = Depends(verify_api_key)):
    row = pd.DataFrame([transaction.model_dump()])[MODEL_FEATURES]
    fraud_probability = float(model.predict_proba(row)[0, 1])
    return {
        "isFraud": bool(fraud_probability >= 0.5),
        "fraud_probability": round(fraud_probability, 4),
    }
