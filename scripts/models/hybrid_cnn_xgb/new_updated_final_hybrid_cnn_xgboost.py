import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, classification_report, roc_curve, auc, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from keras.models import load_model  # ✅ Keras 2.11 model loading
import xgboost as xgb

# === Paths ===
BASE_DIR = "C:/Users/such751/Desktop/AIS/COMP902/DDoS_Project_XGBoost"
TEST_RESULT_DIR = os.path.join(BASE_DIR, "test_result")
os.makedirs(TEST_RESULT_DIR, exist_ok=True)

CSV_PATH = os.path.join(BASE_DIR, "train_IQRClipped_normalized_hybrid_SMOTE.csv")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "best_low_overfit_cnn_model.keras")
XGB_MODEL_PATH = os.path.join(TEST_RESULT_DIR, "final_hybrid_cnn_xgb_model.pkl")
CONF_MATRIX_PATH = os.path.join(TEST_RESULT_DIR, "confusion_matrix_train.png")
METRICS_TXT_PATH = os.path.join(TEST_RESULT_DIR, "train_metrics.txt")
ROC_PATH = os.path.join(TEST_RESULT_DIR, "roc_curve_train.png")
PRC_PATH = os.path.join(TEST_RESULT_DIR, "precision_recall_curve_train.png")

# === Load Data ===
df = pd.read_csv(CSV_PATH)
X_raw = df.drop(columns=["Pairflow", "label"]).values
y = df["label"].values

# === Load CNN Model & Extract Features ===
X_cnn_input = np.expand_dims(X_raw, axis=-1)  # shape: (samples, features, 1)
cnn_model = load_model(CNN_MODEL_PATH)  # ✅ NO `safe_mode` needed for TF 2.11
cnn_features = cnn_model.predict(X_cnn_input, verbose=1)

# === Train-Test Split (only for training evaluation now) ===
X_train, X_val, y_train, y_val = train_test_split(cnn_features, y, test_size=0.2, random_state=42)

# === Train XGBoost Model with overfitting control ===
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    learning_rate=0.03,
    max_depth=3,
    subsample=0.6,
    colsample_bytree=0.6,
    n_estimators=150,
    min_child_weight=10,
    gamma=5.0,
    reg_alpha=5.0,
    reg_lambda=6.0,
    early_stopping_rounds=10,
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)
joblib.dump(xgb_model, XGB_MODEL_PATH)

# === Predict & Evaluate ===
y_pred = xgb_model.predict(X_train)
y_prob = xgb_model.predict_proba(X_train)[:, 1]

acc = accuracy_score(y_train, y_pred)
prec = precision_score(y_train, y_pred)
rec = recall_score(y_train, y_pred)
f1 = f1_score(y_train, y_pred)
report = classification_report(y_train, y_pred)
cm = confusion_matrix(y_train, y_pred)

# === Save Confusion Matrix ===
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"])
plt.title("Confusion Matrix - Training Set")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(CONF_MATRIX_PATH)
plt.close()

# === Save Classification Report ===
with open(METRICS_TXT_PATH, "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Precision: {prec:.4f}\n")
    f.write(f"Recall: {rec:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n\n")
    f.write(report)

# === ROC Curve ===
fpr, tpr, _ = roc_curve(y_train, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve - Training Set")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.savefig(ROC_PATH)
plt.close()

# === Precision-Recall Curve ===
precision, recall, _ = precision_recall_curve(y_train, y_prob)
plt.figure()
plt.plot(recall, precision, label="Precision-Recall Curve")
plt.title("Precision-Recall Curve - Training Set")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.savefig(PRC_PATH)
plt.close()

print("✅ Training & Evaluation Complete. All files saved in:", TEST_RESULT_DIR)
