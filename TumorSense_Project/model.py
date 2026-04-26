import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# ============================================
# STEP 1: Load dataset
# ============================================
df = pd.read_csv("TumorSense.csv")

print("Dataset loaded successfully")
print("Shape of dataset:", df.shape)

# ============================================
# STEP 2: Remove ID column
# ============================================
if "Patient_ID" in df.columns:
    df.drop("Patient_ID", axis=1, inplace=True)

# ============================================
# STEP 3: Encode categorical columns
# ============================================
label_encoders = {}

categorical_cols = [
    "Gender",
    "City",
    "Family_History",
    "Smoking_Habit",
    "Alcohol_Consumption",
    "Tumor_Type"
]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nCategorical columns encoded successfully")

# ============================================
# STEP 4: Scale numerical columns
# ============================================
numerical_cols = [
    "Age",
    "BMI",
    "Blood_Pressure",
    "Tumor_Size_mm",
    "Tumor_Area",
    "MRI_Result_Score",
    "CT_Result_Score"
]

scaler = MinMaxScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("Numerical columns scaled successfully")

# ============================================
# STEP 5: Select features and target
# ============================================
X = df.drop("Tumor_Type", axis=1)
y = df["Tumor_Type"]

print("\nFeatures selected:")
print(X.columns.tolist())

# ============================================
# STEP 6: Train-test split
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ============================================
# STEP 7: Tune Logistic Regression
# ============================================
param_grid = {
    "C": [0.1, 1, 10],
    "solver": ["liblinear", "lbfgs"],
    "class_weight": [None, "balanced"]
}

base_model = LogisticRegression(max_iter=1000, random_state=42)

grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters Found:")
print(grid_search.best_params_)

# ============================================
# STEP 8: Predictions
# ============================================
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# ============================================
# STEP 9: Evaluation Metrics
# ============================================
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
report = classification_report(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nAccuracy:", round(acc, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-Score:", round(f1, 4))
print("AUC-ROC:", round(auc, 4))

print("\nClassification Report:")
print(report)

# ============================================
# STEP 10: Save metrics in CSV
# ============================================
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"],
    "Value": [acc, precision, recall, f1, auc]
})

metrics_df.to_csv("tumorsense_metrics_improved.csv", index=False)
print("\nMetrics saved as tumorsense_metrics_improved.csv")

# ============================================
# STEP 11: Save predictions in CSV
# ============================================
results_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Probability_Malignant": y_prob
})

results_df.to_csv("tumorsense_predictions_improved.csv", index=False)
print("Predictions saved as tumorsense_predictions_improved.csv")

# ============================================
# STEP 12: Plot Confusion Matrix
# ============================================
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("tumorsense_confusion_matrix_improved.png")
plt.show()

print("Confusion matrix image saved as tumorsense_confusion_matrix_improved.png")

# ============================================
# STEP 13: Plot ROC Curve
# ============================================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("tumorsense_roc_curve_improved.png")
plt.show()

print("ROC curve image saved as tumorsense_roc_curve_improved.png")

# ============================================
# STEP 14: Save model, scaler, encoders
# ============================================
joblib.dump(best_model, "tumorsense_model_improved.pkl")
joblib.dump(scaler, "tumorsense_scaler_improved.pkl")
joblib.dump(label_encoders, "tumorsense_encoders_improved.pkl")

print("\nImproved model, scaler, and encoders saved successfully!")