import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

# 1. Load dataset
df = pd.read_csv("credit_underwriting_synthetic.csv")

# 2. Prepare features (drop ID and target)
target_col = "default_flag"
drop_cols = ["applicant_id", target_col]

X = df.drop(columns=drop_cols)
y = df[target_col]

# One-hot encode categorical column (employer_category)
X = pd.get_dummies(X, columns=["employer_category"],
                   drop_first=False, dtype=int)
feature_columns = list(X.columns)

# 3. Train/Test Split (80% train, 20% test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Handle class imbalance cleanly
sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

# 5. Train Gradient Boosting model (no libomp needed!)
model = HistGradientBoostingClassifier(
    max_iter=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
)
model.fit(X_train, y_train, sample_weight=sample_weights)

# 6. Evaluate performance
y_probs = model.predict_proba(X_test)[:, 1]
y_preds = (y_probs >= 0.50).astype(int)

auc = roc_auc_score(y_test, y_probs)
print(f"\nModel ROC-AUC Score: {auc:.4f}")
print("\nClassification Report (threshold = 0.50):")
print(classification_report(y_test, y_preds,
      target_names=["Repaid (0)", "Default (1)"]))

# 7. Save model + feature schema for Phase 3 API
artifact = {
    "model": model,
    "feature_columns": feature_columns,
}
joblib.dump(artifact, "credit_model_artifact.joblib")
print("Saved model artifact to credit_model_artifact.joblib")

# 8. Test SHAP explainability on 1 sample applicant
explainer = shap.TreeExplainer(model)
sample_idx = 0
sample_row = X_test.iloc[[sample_idx]]
sample_prob = float(y_probs[sample_idx])

shap_values = explainer.shap_values(sample_row)[0]

# Rank top 3 features pushing the risk score up or down
contributions = sorted(
    zip(feature_columns, sample_row.iloc[0].values, shap_values),
    key=lambda x: abs(x[2]),
    reverse=True,
)[:3]

# Decision routing
if sample_prob < 0.25:
    decision = "AUTO-APPROVE"
elif sample_prob <= 0.60:
    decision = "MANUAL REVIEW (Grey Zone)"
else:
    decision = "AUTO-DECLINE"

print("\n--- Sample Explainable Underwriting Output ---")
print(f"Predicted Default Probability: {sample_prob:.2%}")
print(f"Decision Bucket: {decision}")
print("Top 3 Driving Factors (SHAP):")
for feat, val, impact in contributions:
    direction = "INCREASES risk" if impact > 0 else "DECREASES risk"
    print(f"  - {feat} = {val} ({direction}, impact: {impact:+.3f})")
