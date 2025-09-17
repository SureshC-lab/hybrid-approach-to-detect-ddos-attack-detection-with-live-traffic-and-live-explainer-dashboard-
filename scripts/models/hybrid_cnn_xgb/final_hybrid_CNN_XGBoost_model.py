import os
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# === Step 1: Define Paths ===
BASE_DIR = "C:/Users/such751/Desktop/AIS/COMP902/DDoS_Project_XGBoost"
os.makedirs(BASE_DIR, exist_ok=True)

DATA_PATH = os.path.join(BASE_DIR, "train_IQRClipped_normalized_hybrid_SMOTE.csv")
MODEL_PATH = os.path.join(BASE_DIR, "final_hybrid_cnn_xgb_model.pkl")
CONF_MATRIX_CSV_PATH = os.path.join(BASE_DIR, "confusion_matrix.csv")
CONF_MATRIX_PNG_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")
REPORT_PATH = os.path.join(BASE_DIR, "training_results.txt")

# === Step 2: Load Dataset ===
data = pd.read_csv(DATA_PATH)

# === Step 3: Define CNN Features ===
selected_features = [
    'bytecount', 'byteperflow', 'dt', 'dur', 'dur_nsec', 'flows',
    'packetins', 'pktcount', 'pktperflow', 'pktrate', 'rx_bytes',
    'tot_dur', 'tx_bytes', 'tx_kbps', 'Protocol_ICMP', 'Protocol_TCP', 'Protocol_UDP'
]
X = data[selected_features]
y = data['label']

# === Step 4: Split for Early Stopping ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# === Step 5: Define and Train XGBoost Model with Enhanced Overfitting Control ===
model = xgb.XGBClassifier(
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

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)

# === Step 6: Evaluate on Train Set ===
y_pred = model.predict(X_train)
cm = confusion_matrix(y_train, y_pred)
acc = accuracy_score(y_train, y_pred)
prec = precision_score(y_train, y_pred)
rec = recall_score(y_train, y_pred)
f1 = f1_score(y_train, y_pred)
report = classification_report(y_train, y_pred)

# === Step 7: Save Outputs ===
joblib.dump(model, MODEL_PATH)
pd.DataFrame(cm, columns=["Pred 0", "Pred 1"], index=["True 0", "True 1"]).to_csv(CONF_MATRIX_CSV_PATH)

# Save confusion matrix as PNG
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(CONF_MATRIX_PNG_PATH)
plt.close()

# Save classification metrics to file
with open(REPORT_PATH, "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Precision: {prec:.4f}\n")
    f.write(f"Recall: {rec:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n\n")
    f.write("=== Classification Report ===\n")
    f.write(report)

# === Step 8: Terminal Output ===
print("✅ Training Complete!")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)
print(f"\n📁 All results saved in: {BASE_DIR}")
