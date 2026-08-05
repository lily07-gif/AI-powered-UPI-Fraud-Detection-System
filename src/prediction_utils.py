import joblib
import pandas as pd

# Load encoder once when the application starts
encoder = joblib.load("models/encoder.pkl")

CATEGORICAL_COLUMNS = [
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job"
]


def prepare_transaction(data: dict):
    """
    Converts one real transaction into model-ready features.
    """

    df = pd.DataFrame([data])

    # Encode categorical columns
    df[CATEGORICAL_COLUMNS] = encoder.transform(df[CATEGORICAL_COLUMNS])

    return df