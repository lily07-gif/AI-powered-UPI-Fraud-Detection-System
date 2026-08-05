import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


def preprocess_data(train_path, test_path):
    # Load datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Remove unnecessary column
    train_df = train_df.drop(columns=["Unnamed: 0"])
    test_df = test_df.drop(columns=["Unnamed: 0"])

    # Convert dates and create new features
    for df in [train_df, test_df]:
        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])

        df["hour"] = df["trans_date_trans_time"].dt.hour
        df["day"] = df["trans_date_trans_time"].dt.day
        df["month"] = df["trans_date_trans_time"].dt.month
        df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek

        df["dob"] = pd.to_datetime(df["dob"])
        df["age"] = df["trans_date_trans_time"].dt.year - df["dob"].dt.year

    # Encode categorical columns
    categorical_columns = [
        "merchant",
        "category",
        "gender",
        "city",
        "state",
        "job"
    ]

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    train_df[categorical_columns] = encoder.fit_transform(
        train_df[categorical_columns]
    )

    test_df[categorical_columns] = encoder.transform(
        test_df[categorical_columns]
    )

    # Drop unused columns
    drop_columns = [
        "trans_date_trans_time",
        "dob",
        "first",
        "last",
        "street",
        "trans_num",
        "cc_num"
    ]

    train_df = train_df.drop(columns=drop_columns)
    test_df = test_df.drop(columns=drop_columns)

    # Split features and target
    X_train = train_df.drop("is_fraud", axis=1)
    y_train = train_df["is_fraud"]

    X_test = test_df.drop("is_fraud", axis=1)
    y_test = test_df["is_fraud"]

    return X_train, X_test, y_train, y_test, encoder