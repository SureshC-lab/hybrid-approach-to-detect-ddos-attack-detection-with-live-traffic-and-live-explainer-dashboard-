import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model, Model
from tensorflow.keras import Input

# === Step 1: Load Dataset ===
print("📂 Loading training dataset...")
df = pd.read_csv("train_IQRClipped_normalized_hybrid_SMOTE.csv")

# === Step 2: Select Features ===
selected_features = [
    'Pairflow', 'bytecount', 'byteperflow', 'dt', 'dur', 'dur_nsec',
    'flows', 'packetins', 'pktcount', 'pktperflow', 'pktrate',
    'rx_bytes', 'tot_dur', 'tx_bytes', 'tx_kbps',
    'Protocol_ICMP', 'Protocol_TCP', 'Protocol_UDP'
]
X = df[selected_features].astype('float32').values
y = df['label'].values

# === Step 3: Train-Test Split ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# === Step 4: Load CNN Model ===
print("🔁 Loading CNN model...")
cnn = load_model("best_low_overfit_cnn_model.keras")

# === Step 5: Reshape If Needed ===
if len(cnn.input_shape) == 3:
    print("🔧 Reshaping input for Conv1D CNN...")
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))

# === Step 6: Build CNN Feature Extractor ===
_ = cnn.predict(X_train[:1])
input_tensor = Input(shape=X_train.shape[1:])
x = input_tensor
for layer in cnn.layers[:-1]:
    x = layer(x)
feature_extractor = Model(inputs=input_tensor, outputs=x)

# === Step 7: Extract Features ===
print("📡 Extracting CNN features...")
X_train_feat = feature_extractor.predict(X_train)
X_val_feat = feature_extractor.predict(X_val)

# === Step 8: Train RF with Maximum Overfitting Control ===
print("🌳 Training Random Forest classifier with overfitting control...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=25,
    min_samples_leaf=15,
    max_features='sqrt',
    max_samples=0.85,
    oob_score=True,
    class_weight='balanced_subsample',
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_feat, y_train)

# === Step 9: Save Final Model ===
print("💾 Saving model as 'very_final_updated_hybrid_CNN_RF_model.pkl'...")
joblib.dump(rf, "very_final_updated_hybrid_CNN_RF_model.pkl")

# === Step 10: Evaluate on Validation Set ===
y_pred = rf.predict(X_val_feat)
print("\n📊 Classification Report:")
print(classification_report(y_val, y_pred))
print("📉 Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))
print(f"\n🧪 OOB Score: {rf.oob_score_:.4f}")

# === Step 11: Per-Tree Accuracy Report ===
print("🔍 Saving per-tree accuracy report...")
tree_accuracies = []
for i, tree in enumerate(rf.estimators_):
    acc = accuracy_score(y_val, tree.predict(X_val_feat))
    tree_accuracies.append((i + 1, acc))

results_df = pd.DataFrame(tree_accuracies, columns=["Tree_Index", "Accuracy"])
results_df.to_csv("per_tree_accuracy_report_very_final.csv", index=False)

# === Step 12: Plot ===
plt.figure(figsize=(12, 6))
plt.plot(results_df["Tree_Index"], results_df["Accuracy"], marker='o', label="Tree Accuracy")
plt.axhline(y=rf.oob_score_, color='red', linestyle='--', label=f"OOB Score = {rf.oob_score_:.4f}")
plt.title("Per Tree Accuracy (very_final_updated_hybrid_CNN_RF_model)")
plt.xlabel("Tree Index")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("tree_accuracy_comparison_very_final.png")
plt.show()
