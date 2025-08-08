# step3_random_forest.py
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# --- 1. Load dataset ---
df = pd.read_csv(r"data\PS_20174392719_1491204439457_log.csv")

# --- 2. Drop unnecessary columns ---
df = df.drop(['nameOrig', 'nameDest'], axis=1)

# --- 3. One-hot encode 'type' ---
df = pd.get_dummies(df, columns=['type'], drop_first=True)

# --- 4. Define features and target ---
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# --- 5. Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 6. Handle imbalance with SMOTE ---
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("Original training set shape:", X_train.shape, y_train.shape)
print("Resampled training set shape:", X_train_res.shape, y_train_res.shape)

# --- 7. Train Random Forest ---
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_res, y_train_res)

# --- 8. Predictions ---
y_pred = model.predict(X_test)

# --- 9. Evaluation ---
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- 10. Save model and feature names ---
joblib.dump(model, "fraud_model_rf.pkl")
joblib.dump(list(X_train_res.columns), "model_features.pkl")
print("Model and feature names saved.")
