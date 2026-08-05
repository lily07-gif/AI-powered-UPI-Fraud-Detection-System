from src.inference import prepare_transaction
from pydantic import BaseModel
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load model
model = joblib.load("models/random_forest_v2.pkl")


# Define the transaction model
class Transaction(BaseModel):
    merchant: float
    category: float
    amt: float
    gender: float
    city: float
    state: float
    zip: int
    lat: float
    long: float
    city_pop: int
    job: float
    unix_time: int
    merch_lat: float
    merch_long: float
    hour: int
    day: int
    month: int
    day_of_week: int
    age: int


@app.get("/")
def home():
    return {
        "message": "UPI Fraud Detection API is running!"
    }


@app.post("/predict")
def predict(transaction: Transaction):

    sample = prepare_transaction(transaction.model_dump())

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]

    return {
        "prediction": int(prediction),
        "fraud_probability": float(probability)
    }