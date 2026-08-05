import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# Remove unnecessary column
train_df = train_df.drop(columns=["Unnamed: 0"])
test_df = test_df.drop(columns=["Unnamed: 0"])

# Convert dates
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

train_df[categorical_columns] = encoder.fit_transform(train_df[categorical_columns])
test_df[categorical_columns] = encoder.transform(test_df[categorical_columns])

# Remove columns not used for training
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

# Split into features and target
X_train = train_df.drop("is_fraud", axis=1)
y_train = train_df["is_fraud"]

X_test = test_df.drop("is_fraud", axis=1)
y_test = test_df["is_fraud"]

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)


model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

import joblib

joblib.dump(model, "models/random_forest_v2.pkl")

print("\nModel saved successfully!")

# Feature Importance
feature_importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")
print(importance_df.head(10))

importance_df.to_csv(
    "results/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")