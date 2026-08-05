import joblib
import pandas as pd

# Load model
model = joblib.load("models/random_forest_v2.pkl")

# Load encoder (we'll use it later for real transactions)
encoder = joblib.load("models/encoder.pkl")

# Example transaction (already in encoded format)
sample_transaction = pd.DataFrame([{
    "merchant": 100,
    "category": 5,
    "amt": 15000,
    "gender": 1,
    "city": 250,
    "state": 20,
    "zip": 560001,
    "lat": 12.97,
    "long": 77.59,
    "city_pop": 1000000,
    "job": 150,
    "unix_time": 1577836800,
    "merch_lat": 12.98,
    "merch_long": 77.60,
    "hour": 2,
    "day": 15,
    "month": 8,
    "day_of_week": 4,
    "age": 30
}])

# Predict
prediction = model.predict(sample_transaction)[0]
probability = model.predict_proba(sample_transaction)[0][1]

# Display result
print("=" * 40)

if prediction == 1:
    print("Prediction : FRAUD")
else:
    print("Prediction : GENUINE")

print(f"Fraud Probability : {probability:.4f}")

print("=" * 40)