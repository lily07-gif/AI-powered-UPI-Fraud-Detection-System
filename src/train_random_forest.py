import joblib
import pandas as pd

from preprocessing import preprocess_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load preprocessed data
X_train, X_test, y_train, y_test, encoder = preprocess_data(
    "data/train.csv",
    "data/test.csv"
)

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

# Save model
joblib.dump(model, "models/random_forest_v2.pkl")

# Save encoder
joblib.dump(encoder, "models/encoder.pkl")

print("\nModel and encoder saved successfully!")

# Feature importance
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features")
print(importance_df.head(10))

importance_df.to_csv(
    "results/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")