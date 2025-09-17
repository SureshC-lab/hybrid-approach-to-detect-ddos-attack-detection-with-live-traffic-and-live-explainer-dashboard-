import os
import pandas as pd
import joblib
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# === Step 1: Paths ===
BASE_DIR = "C:/Users/such751/Desktop/AIS/COMP902/DDoS_Project_XGBoost"
os.makedirs(BASE_DIR, exist_ok=True)

TEST_DATA_PATH = os.path.join(BASE_DIR, "test_IQRClipped_normalized.csv")
MODEL_PATH = os.path.join(BASE_DIR, "final_hybrid_cnn_xgb_model.pkl")
VAL_CONF_MATRIX_PNG = os.path.join(BASE_DIR, "validation_confusion_matrix.png")
TEST_CONF_MATRIX_PNG = os.path.join(BASE_DIR, "test_confusion_matrix.png")
REPORT_PATH = os.path.join(BASE_DIR, "test_results.txt")

# === Step 2: Load Dataset & Model ===
df = pd.read_csv(TEST_DATA_PATH)
model = joblib.load(MODEL_PATH)

# === Step 3: Feature Selection ===
selected_features = [
    'bytecount', 'byteperflow', 'dt', 'dur', 'dur_nsec', 'flows',
    'packetins', 'pktcount', 'pktperflow', 'pktrate', 'rx_bytes',
    'tot_dur', 'tx_bytes', 'tx_kbps', 'Protocol_ICMP', 'Protocol_TCP', 'Protocol_UDP'
]
X = df[selected_features]
y = df['label']

# === Step 4: Split 50% Validation / 50% Test ===
X_val, X_test, y_val, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# === Step 5: Predict on Both Sets ===
y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)

# === Step 6: Metrics Function ===
def evaluate(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    return cm, acc, prec, rec, f1, report

# === Step 7: Evaluate ===
cm_val, acc_val, prec_val, rec_val, f1_val, report_val = evaluate(y_val, y_val_pred, "Validation")
cm_test, acc_test, prec_test, rec_test, f1_test, report_test = evaluate(y_test, y_test_pred, "Test")

# === Step 8: Save Confusion Matrices ===
def plot_confusion(cm, path, title):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

plot_confusion(cm_val, VAL_CONF_MATRIX_PNG, "Validation Confusion Matrix")
plot_confusion(cm_test, TEST_CONF_MATRIX_PNG, "Test Confusion Matrix")

# === Step 9: Save Results to File ===
with open(REPORT_PATH, "w") as f:
    f.write("=== VALIDATION SET RESULTS ===\n")
    f.write(f"Accuracy: {acc_val:.4f}\n")
    f.write(f"Precision: {prec_val:.4f}\n")
    f.write(f"Recall: {rec_val:.4f}\n")
    f.write(f"F1 Score: {f1_val:.4f}\n")
    f.write("\n" + report_val + "\n")

    f.write("=== TEST SET RESULTS ===\n")
    f.write(f"Accuracy: {acc_test:.4f}\n")
    f.write(f"Precision: {prec_test:.4f}\n")
    f.write(f"Recall: {rec_test:.4f}\n")
    f.write(f"F1 Score: {f1_test:.4f}\n")
    f.write("\n" + report_test + "\n")

# === Step 10: Print to Terminal ===
print("✅ Evaluation Complete!")
print("\n=== VALIDATION SET ===")
print(f"Accuracy: {acc_val:.4f}")
print(f"Precision: {prec_val:.4f}")
print(f"Recall: {rec_val:.4f}")
print(f"F1 Score: {f1_val:.4f}")
print("\nConfusion Matrix:\n", cm_val)

print("\n=== TEST SET ===")
print(f"Accuracy: {acc_test:.4f}")
print(f"Precision: {prec_test:.4f}")
print(f"Recall: {rec_test:.4f}")
print(f"F1 Score: {f1_test:.4f}")
print("\nConfusion Matrix:\n", cm_test)

print(f"\n📁 All outputs saved to: {BASE_DIR}")
