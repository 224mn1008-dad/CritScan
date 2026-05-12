"""
Mineral classification model training.

Trains a Random Forest classifier on the spectral training dataset.
Evaluates accuracy on held-out test data and saves the trained model
to disk for use by the inference engine.
"""

import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---- Path setup ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
MODELS_DIR = os.path.join(SCRIPT_DIR, "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ---- Load training data ----
data_path = os.path.join(DATA_DIR, "mineral_training_data.csv")
data = pd.read_csv(data_path)
print(f"Loaded {len(data)} scans from {data_path}")
print(f"Minerals: {sorted(data['mineral'].unique())}")


# ---- Separate features (X) and labels (y) ----
X = data.drop("mineral", axis=1)
y = data["mineral"]


# ---- Train / test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples:     {len(X_test)}")


# ---- Train Random Forest classifier ----
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)


# ---- Evaluate ----
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nTest accuracy: {accuracy * 100:.1f}%")
print(f"Correct: {sum(predictions == y_test)} / {len(y_test)}")

print("\nClassification report:")
print(classification_report(y_test, predictions))

print("Confusion matrix:")
minerals_list = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=minerals_list)
cm_df = pd.DataFrame(cm, index=minerals_list, columns=minerals_list)
print(cm_df)


# ---- Feature importance ----
importance = pd.DataFrame({
    "channel": X.columns,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

print("\nTop 5 most informative channels:")
print(importance.head(5).to_string(index=False))


# ---- Save trained model ----
model_path = os.path.join(MODELS_DIR, "mineral_model.pkl")
joblib.dump(model, model_path)
print(f"\nModel saved to: {model_path}")