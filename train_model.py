import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# 1. Dataset Column Names
# -----------------------------
columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]


# -----------------------------
# 2. Load Dataset
# -----------------------------
df = pd.read_csv(
    "data/processed.cleveland.data",
    names=columns,
    na_values="?"
)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# -----------------------------
# 3. Convert Target to Binary
# -----------------------------
# Original dataset:
# 0 = absence
# 1, 2, 3, 4 = presence
#
# We convert it into:
# 0 = No disease label
# 1 = Disease presence label

df["target"] = (df["target"] > 0).astype(int)


# -----------------------------
# 4. Separate Features & Target
# -----------------------------
X = df.drop("target", axis=1)
y = df["target"]


# -----------------------------
# 5. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------
# 6. Create ML Pipeline
# -----------------------------
# Median imputer handles missing values.
# StandardScaler scales numerical features.
# Logistic Regression performs classification.

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# -----------------------------
# 7. Train Model
# -----------------------------
model.fit(X_train, y_train)


# -----------------------------
# 8. Evaluate Model
# -----------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n----------------------------")
print("MODEL RESULTS")
print("----------------------------")

print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# -----------------------------
# 9. Save Trained Model
# -----------------------------
joblib.dump(model, "model/heart_disease_model.pkl")

print("\nModel saved successfully!")
print("Location: model/heart_disease_model.pkl")