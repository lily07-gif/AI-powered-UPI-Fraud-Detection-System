import pandas as pd

# Load datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print("=" * 50)
print("TRAIN DATASET INFORMATION")
print("=" * 50)

# Shape
print("\nShape:")
print(train_df.shape)

# Columns
print("\nColumns:")
print(train_df.columns)

# Missing values
print("\nMissing Values:")
print(train_df.isnull().sum())

# Data types
print("\nData Types:")
print(train_df.dtypes)

# Fraud distribution
print("\nFraud Distribution:")
print(train_df["is_fraud"].value_counts())