import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GaussianNoise
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical

# === Step 1: Load Dataset ===
print("📥 Loading dataset...")
df = pd.read_csv("train_IQRClipped_normalized_hybrid_SMOTE.csv")

# === Step 2: Features & Labels ===
X = df.drop(columns=["label"]).values
y = df["label"].values

# === Step 3: Encode Labels ===
le = LabelEncoder()
y = le.fit_transform(y)
y_cat = to_categorical(y)

# === Step 4: Normalize Features ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Step 5: Split Train and Validation (85/15) ===
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y_cat, test_size=0.15, stratify=y_cat, random_state=42
)

# === Step 6: Build CNN Model with Strong Regularization ===
print("🧠 Building strong regularized CNN model...")
model = Sequential([
    GaussianNoise(0.1, input_shape=(X_scaled.shape[1],)),  # Input layer with noise
    Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),
    
    Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),
    
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),

    Dense(y_cat.shape[1], activation='softmax')
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# === Step 7: Setup Callbacks ===
checkpoint = ModelCheckpoint(
    filepath="best_low_overfit_cnn_model.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

csv_logger = CSVLogger("full_epoch_log_low_overfit.csv", append=False)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    verbose=1
)

# === Step 8: Train the Model ===
print("🚀 Training started...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[checkpoint, csv_logger, reduce_lr],
    verbose=1
)

# === Step 9: Summary ===
print("\n✅ Training complete.")
print("🔹 Final model saved as: best_low_overfit_cnn_model.keras")
print("📜 Training log saved as: full_epoch_log_low_overfit.csv")
