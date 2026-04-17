import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import make_scorer, f1_score


# -------------------------------
# 1. Load Data
# -------------------------------
df = pd.read_csv("data/telecom_churn.csv")

# Drop ID column
df = df.drop(columns=["customer_id"])

# Separate features and target
X = df.drop("churned", axis=1)
y = df["churned"]


# -------------------------------
# 2. Preprocessing
# -------------------------------
numeric_features = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls"
]

categorical_features = [
    "gender",
    "senior_citizen",
    "contract_type",
    "internet_service",
    "payment_method",
    "has_partner",
    "has_dependents"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# -------------------------------
# 3. Model
# -------------------------------
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ]
)

# -------------------------------
# 4. Stratified CV
# -------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

train_sizes = np.linspace(0.1, 1.0, 5)

train_sizes, train_scores, val_scores = learning_curve(
    pipeline,
    X,
    y,
    cv=cv,
    scoring="f1",
    train_sizes=train_sizes,
    n_jobs=-1
)

# -------------------------------
# 5. Compute Mean & Std
# -------------------------------
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)

val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)


# -------------------------------
# 6. Plot Learning Curve
# -------------------------------
plt.figure(figsize=(8, 6))

plt.plot(train_sizes, train_mean, label="Training F1 Score")
plt.plot(train_sizes, val_mean, label="Validation F1 Score")

plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.2
)

plt.fill_between(
    train_sizes,
    val_mean - val_std,
    val_mean + val_std,
    alpha=0.2
)

plt.xlabel("Training Set Size")
plt.ylabel("F1 Score")
plt.title("Learning Curve - Logistic Regression (Telecom Churn)")
plt.legend()
plt.grid(True)

# -------------------------------
# 7. Save to Output Directory
# -------------------------------
output_dir = "Output"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "learning_curve_logistic_regression.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"Learning curve saved to: {output_path}")

plt.show()