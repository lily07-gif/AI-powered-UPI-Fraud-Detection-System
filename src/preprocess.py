import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
# Load datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# Remove unnecessary column
train_df = train_df.drop(columns=["Unnamed: 0"])
test_df = test_df.drop(columns=["Unnamed: 0"])

# Convert transaction time
for df in [train_df, test_df]:
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])

    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day"] = df["trans_date_trans_time"].dt.day
    df["month"] = df["trans_date_trans_time"].dt.month
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek

    df["dob"] = pd.to_datetime(df["dob"])
    df["age"] = df["trans_date_trans_time"].dt.year - df["dob"].dt.year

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

print(train_df[categorical_columns].head())