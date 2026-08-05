from preprocessing import preprocess_data

X_train, X_test, y_train, y_test, encoder = preprocess_data(
    "data/train.csv",
    "data/test.csv"
)

print(X_train.columns.tolist())