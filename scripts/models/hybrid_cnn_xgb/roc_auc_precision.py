import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model  # ✅ use TF's loader
import joblib

# === Step 1: Load and Prepare Test Data ===
df = pd.read_csv("test_IQRClipped_normalized.csv")
features = [
    'bytecount', 'byteperflow', 'dt', 'dur', 'dur_nsec', 'flows',
    'packetins', 'pktcount', 'pktperflow', 'pktrate', 'rx_bytes',
    'tot_dur', 'tx_bytes', 'tx_kbps', 'Protocol_ICMP', 'Protocol_TCP', 'Protocol_UDP'
]
X = df[features]
y = df['label'].values

# === Step 2: Preprocess for CNN ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

# === Step 3: 50/50 Split for Test and Validation ===
X_val, X_test, y_val, y_test = train_test_split(X_scaled, y_cat, test_size=0.5, random_state=42)
y_test_labels = np.argmax(y_test, axis=1)

# === Step 4: Load Models ===
cnn_model = load_model("best_low_overfit_cnn_model.keras")  # ✅ use TF loader
xgb_model = joblib.load("final_hybrid_cnn_xgb_model.pkl")

# === Step 5: Predict Probabilities ===
cnn_probs = cnn_model.predict(X_test)[:, 1]
xgb_probs = xgb_model.predict_proba(X[-X_test.shape[0]:])[:, 1]
xgb_labels = y[-X_test.shape[0]:]

# === Step 6: ROC and AUC ===
fpr_cnn, tpr_cnn, _ = roc_curve(y_test_labels, cnn_probs)
roc_auc_cnn = auc(fpr_cnn, tpr_cnn)

fpr_xgb, tpr_xgb, _ = roc_curve(xgb_labels, xgb_probs)
roc_auc_xgb = auc(fpr_xgb, tpr_xgb)

plt.figure(figsize=(8, 6))
plt.plot(fpr_cnn, tpr_cnn, label=f'CNN (AUC = {roc_auc_cnn:.4f})', color='blue')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {roc_auc_xgb:.4f})', color='green')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: CNN vs XGBoost")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curve_cnn_vs_xgb.png")
plt.show()

# === Step 7: Precision-Recall ===
prec_cnn, rec_cnn, _ = precision_recall_curve(y_test_labels, cnn_probs)
ap_cnn = average_precision_score(y_test_labels, cnn_probs)

prec_xgb, rec_xgb, _ = precision_recall_curve(xgb_labels, xgb_probs)
ap_xgb = average_precision_score(xgb_labels, xgb_probs)

plt.figure(figsize=(8, 6))
plt.plot(rec_cnn, prec_cnn, label=f'CNN (AP = {ap_cnn:.4f})', color='blue')
plt.plot(rec_xgb, prec_xgb, label=f'XGBoost (AP = {ap_xgb:.4f})', color='green')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve: CNN vs XGBoost")
plt.legend(loc="upper right")
plt.grid(True)
plt.tight_layout()
plt.savefig("pr_curve_cnn_vs_xgb.png")
plt.show()
