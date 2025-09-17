import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === Step 1: Load test dataset ===
print("📂 Loading test dataset...")
df = pd.read_csv("test_IQRClipped_normalized.csv")

# === Step 2: Select features used in training ===
selected_features = [
    'Pairflow', 'bytecount', 'byteperflow', 'dt', 'dur', 'dur_nsec',
    'flows', 'packetins', 'pktcount', 'pktperflow', 'pktrate',
    'rx_bytes', 'tot_dur', 'tx_bytes', 'tx_kbps',
    'Protocol_ICMP', 'Protocol_TCP', 'Protocol_UDP'
]

X = df[selected_features].values.astype('float32')
y = df['label'].values

# === Step 3: Encode labels ===
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

# === Step 4: Split 50% validation / 50% test ===
X_val, X_test, y_val, y_test = train_test_split(X, y_cat, test_size=0.5, stratify=y_cat, random_state=42)

# === Step 5: Load trained model ===
print("📦 Loading model: best_low_overfit_cnn_model.keras")
model = load_model("best_low_overfit_cnn_model.keras")

# === Step 6: Evaluate model ===
print("\n🔍 Validation Results:")
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
print(f"✅ Accuracy: {val_accuracy:.4f} | ❌ Loss: {val_loss:.4f}")

print("\n🔍 Test Results:")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Accuracy: {test_accuracy:.4f} | ❌ Loss: {test_loss:.4f}")

# === Step 7: Predictions ===
y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# === Step 8: Classification Report and Confusion Matrix ===
target_names = [str(cls) for cls in le.classes_]

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred_classes, target_names=target_names))

conf_matrix = confusion_matrix(y_true, y_pred_classes)
print("\n🧩 Confusion Matrix:")
print(conf_matrix)

# === Step 9: Confusion Matrix Plot ===
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Test Set (Low Overfit CNN)")
plt.tight_layout()
plt.savefig("confusion_matrix_best_low_overfit_cnn.png")
plt.show()
