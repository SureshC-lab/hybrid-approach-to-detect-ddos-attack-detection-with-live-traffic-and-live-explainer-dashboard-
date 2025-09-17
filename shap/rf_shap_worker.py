#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP worker for Hybrid CNN+RF (RF on CNN embeddings).

Reads the tail of rf_logs/predictions.csv (which already contains the 18
features the CNN expects), regenerates embeddings, computes Tree SHAP
for the RandomForest, and writes a tidy Parquet with 1-D columns only.
"""

import os, time, argparse
import numpy as np
import pandas as pd
import joblib
import shap
from tensorflow.keras.models import load_model, Model

# ---------- Paths ----------
LOG_DIR    = "/home/suresh/traffic_logs"
RF_DIR     = os.path.join(LOG_DIR, "rf_logs")
PRED_CSV   = os.path.join(RF_DIR, "predictions.csv")
SHAP_PQ    = os.path.join(RF_DIR, "shap_recent.parquet")

MODELS_DIR = "/home/suresh/explainer_dashboard/models"
CNN_PATH   = os.path.join(MODELS_DIR, "best_low_overfit_cnn_model.h5")
RF_PATH    = os.path.join(MODELS_DIR, "very_final_updated_hybrid_CNN_RF_model.pkl")

# ---------- Config ----------
LIVE_INTERVAL = 4      # seconds between refreshes
EMBED_BATCH   = 4096

FEAT_5  = ["eth_type","ip_proto","src_port","dst_port","length"]
PAD     = [f"f{i}" for i in range(6,19)]
FEAT_18 = FEAT_5 + PAD

TRAFFIC_COLS = [
    "ts","dpid","in_port","eth_type","ip_proto",
    "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length"
]

KEEP_FOR_DASH = [
    "ts","dpid","in_port","eth_type","ip_proto",
    "src_port","dst_port","length","prob1","pred"
]

# ---------- Helpers ----------
def df_to_features(df: pd.DataFrame) -> np.ndarray:
    """Build the 18-dim input the CNN was trained on (5 true + 13 zero pads)."""
    X = np.zeros((len(df), 18), dtype="float32")
    five = (
        df[FEAT_5]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype="float32")
    )
    X[:, :5] = five
    return X

def build_embed_model() -> Model:
    cnn = load_model(CNN_PATH)
    try:
        out = cnn.get_layer("embed").output
        print("[INFO] Using named layer 'embed'")
    except Exception:
        out = cnn.layers[-2].output
        print("[INFO] Using penultimate layer")
    return Model(inputs=cnn.input, outputs=out)

def compute_embeddings(embed_model: Model, X18: np.ndarray) -> np.ndarray:
    return embed_model.predict(X18, batch_size=EMBED_BATCH, verbose=0)

def read_tail_predictions(window: int) -> pd.DataFrame:
    if not os.path.exists(PRED_CSV) or os.path.getsize(PRED_CSV) == 0:
        return pd.DataFrame()
    # read only the columns we care about
    need = set(TRAFFIC_COLS + FEAT_18 + ["model","prob1","pred"])
    df = pd.read_csv(PRED_CSV, usecols=lambda c: c in need)
    if window is not None and len(df) > window:
        df = df.tail(window).copy()
    return df

def normalize_shap_to_2d(shv) -> np.ndarray:
    """
    Accept SHAP output in various forms and return a 2-D (n, d) matrix
    for a single class (positive class if available).
    """
    # sklearn RF often returns a list (one (n,d) per class)
    if isinstance(shv, list):
        arr = shv[1] if len(shv) > 1 else shv[0]
    else:
        arr = np.asarray(shv)

    # Now arr may be (n,d), (n,d,c) or (n,)
    if arr.ndim == 3:
        # (n, d, c) -> select positive class 1 if present, else 0
        c = arr.shape[-1]
        arr = arr[:, :, 1] if c > 1 else arr[:, :, 0]
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array ndim={arr.ndim}, shape={arr.shape}")

    return arr  # (n, d)

def tidy_from_shap_matrix(sh_mat: np.ndarray) -> pd.DataFrame:
    """
    Convert a 2-D SHAP matrix (n, d) into a tidy DataFrame with
    1-D columns: sh_e0..sh_e{d-1} and abs_shap_sum.
    """
    n, d = sh_mat.shape
    cols = [f"sh_e{i}" for i in range(d)]
    df = pd.DataFrame(sh_mat, columns=cols)
    df["abs_shap_sum"] = np.abs(sh_mat).sum(axis=1)
    return df

def compute_and_write(window: int, embed_model: Model, rf_model):
    df = read_tail_predictions(window)
    if df.empty:
        print("[INFO] Nothing in predictions yet.")
        return

    X18     = df_to_features(df)
    embeds  = compute_embeddings(embed_model, X18)      # (n, D)

    expl = shap.TreeExplainer(rf_model)
    shv  = expl.shap_values(embeds, check_additivity=False)

    # Debug info (one-time): what did we get back?
    try:
        if isinstance(shv, list):
            print(f"[DEBUG] SHAP list with class shapes: {[a.shape for a in shv]}")
        else:
            print(f"[DEBUG] SHAP array shape: {getattr(shv, 'shape', None)}")
    except Exception:
        pass

    sh_mat = normalize_shap_to_2d(shv)                  # (n, D) guaranteed
    tidy   = tidy_from_shap_matrix(sh_mat)              # 1-D columns only

    keep_cols = [c for c in KEEP_FOR_DASH if c in df.columns]
    ctx = df[keep_cols].reset_index(drop=True)
    out = pd.concat([ctx, tidy], axis=1)
    out.to_parquet(SHAP_PQ, index=False)
    print(f"[INFO] Wrote SHAP for {len(out)} rows -> {SHAP_PQ}")

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live","once"], default="live")
    ap.add_argument("--window", type=int, default=8000)
    args = ap.parse_args()

    os.makedirs(RF_DIR, exist_ok=True)
    print("[INFO] Loading models...")
    embed_model = build_embed_model()
    rf_model    = joblib.load(RF_PATH)
    print("[INFO] Models ready.")

    if args.mode == "once":
        compute_and_write(args.window, embed_model, rf_model)
        return

    while True:
        try:
            compute_and_write(args.window, embed_model, rf_model)
            time.sleep(LIVE_INTERVAL)
        except KeyboardInterrupt:
            print("\n[INFO] Stopped.")
            break
        except Exception as e:
            print("[WARN]", e)
            time.sleep(LIVE_INTERVAL)

if __name__ == "__main__":
    main()