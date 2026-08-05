import joblib
import pandas as pd

# Load encoder
encoder = joblib.load("models/encoder.pkl")

# Columns that need encoding
categorical_columns = [
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job"
]

# Final feature order expected by the model
FEATURE_ORDER = [
    "merchant",
    "category",
    "amt",
    "gender",
    "city",
    "state",
    "zip",
    "lat",
    "long",
    "city_pop",
    "job",
    "unix_time",
    "merch_lat",
    "merch_long",
    "hour",
    "day",
    "month",
    "day_of_week",
    "age"
]


def prepare_transaction(transaction: dict):
    """
    Converts a raw transaction into the exact format
    expected by the trained Random Forest model.
    """

    df = pd.DataFrame([transaction])

    # Convert transaction time
    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    # Create time features
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day"] = df["trans_date_trans_time"].dt.day
    df["month"] = df["trans_date_trans_time"].dt.month
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek

    # Convert DOB
    df["dob"] = pd.to_datetime(df["dob"])

    # Create age
    df["age"] = (
        df["trans_date_trans_time"].dt.year
        - df["dob"].dt.year
    )

    # Encode categorical columns
    df[categorical_columns] = encoder.transform(
        df[categorical_columns]
    )

    # Drop unused columns
    df = df.drop(columns=[
        "trans_date_trans_time",
        "dob",
        "first",
        "last",
        "street",
        "trans_num",
        "cc_num"
    ])

    # Arrange columns in training order
    df = df[FEATURE_ORDER]

    return df