#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid live inference: CNN (prob + embeddings) + RF(on embeddings)
Input : /home/suresh/traffic_logs/rf_logs/live_traffic.csv
Output: /home/suresh/traffic_logs/rf_logs/predictions.csv
"""

import os, time, io, csv, argparse
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model, Model

# ---------------- Paths / constants ----------------
LOG_DIR   = "/home/suresh/traffic_logs"
RF_DIR    = os.path.join(LOG_DIR, "rf_logs")
SRC_CSV   = os.path.join(RF_DIR, "live_traffic.csv")
DEST_CSV  = os.path.join(RF_DIR, "predictions.csv")

MODELS_DIR = "/home/suresh/explainer_dashboard/models"
CNN_PATH   = os.path.join(MODELS_DIR, "best_low_overfit_cnn_model.h5")
RF_PATH    = os.path.join(MODELS_DIR, "very_final_updated_hybrid_CNN_RF_model.pkl")

POLL_SEC    = 0.5
BATCH_ROWS  = 4096
PRED_BATCH  = 4096
ALPHA       = 0.5
THRESHOLD   = 0.5

TRAFFIC_COLS = [
    "ts","dpid","in_port","eth_type","ip_proto",
    "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length"
]
FEAT_5  = ["eth_type","ip_proto","src_port","dst_port","length"]
PAD     = [f"f{i}" for i in range(6,19)]
FEAT_18 = FEAT_5 + PAD

def ensure_dest_header():
    os.makedirs(RF_DIR, exist_ok=True)
    if not os.path.exists(DEST_CSV) or os.path.getsize(DEST_CSV) == 0:
        header = TRAFFIC_COLS + FEAT_18 + ["model","prob1_cnn","prob1_rf","prob1","pred"]
        with open(DEST_CSV, "w", newline="") as f:
            csv.writer(f).writerow(header)

def df_to_features(df: pd.DataFrame) -> np.ndarray:
    """Build 18-dim features (5 real + 13 zeros)."""
    X = np.zeros((len(df), 18), dtype="float32")
    five = df[FEAT_5].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype="float32")
    X[:, :5] = five
    return X

def cnn_probs_and_embed(cnn_model, embed_model, X) -> tuple[np.ndarray, np.ndarray]:
    """Return positive-class prob from CNN and embeddings for the SAME rows."""
    probs = cnn_model.predict(X, batch_size=PRED_BATCH, verbose=0)
    # Normalize shapes: (N,2) -> positive class; (N,1)->[:,0]; (N,) -> itself
    if probs.ndim == 2 and probs.shape[1] == 2:
        prob1_cnn = probs[:, 1].astype(np.float32).ravel()
    elif probs.ndim == 2 and probs.shape[1] == 1:
        prob1_cnn = probs[:, 0].astype(np.float32).ravel()
    else:
        prob1_cnn = probs.astype(np.float32).ravel()

    emb = embed_model.predict(X, batch_size=PRED_BATCH, verbose=0)
    return prob1_cnn, emb

def batch_predict(cnn_model, embed_model, rf, X):
    prob1_cnn, emb = cnn_probs_and_embed(cnn_model, embed_model, X)

    if hasattr(rf, "predict_proba"):
        prob1_rf = rf.predict_proba(emb)[:, 1].astype(np.float32).ravel()
    else:
        z = rf.decision_function(emb)
        prob1_rf = (1.0 / (1.0 + np.exp(-z))).astype(np.float32).ravel()

    # Safety: enforce equal length if anything upstream diverges
    n = min(prob1_cnn.size, prob1_rf.size)
    if prob1_cnn.size != prob1_rf.size:
        print(f"[WARN] prob length mismatch cnn={prob1_cnn.size} rf={prob1_rf.size}; truncating to {n}")
    prob1_cnn = prob1_cnn[:n]
    prob1_rf  = prob1_rf[:n]

    prob1 = ALPHA * prob1_cnn + (1.0 - ALPHA) * prob1_rf
    pred  = (prob1 >= THRESHOLD).astype(int)
    return prob1_cnn, prob1_rf, prob1, pred

def append_out(df_batch, X, p_cnn, p_rf, p_final, pred):
    feat_df = pd.DataFrame(X, columns=FEAT_18)
    out = pd.concat([df_batch.reset_index(drop=True), feat_df], axis=1)
    out["model"]      = "CNN+RF"
    out["prob1_cnn"]  = p_cnn
    out["prob1_rf"]   = p_rf
    out["prob1"]      = p_final
    out["pred"]       = pred
    out.to_csv(DEST_CSV, mode="a", header=False, index=False)

# ---------------- Main ----------------
def run_once(window: int | None):
    """Backfill the whole file (or last 'window' rows) and exit."""
    ensure_dest_header()
    if not os.path.exists(SRC_CSV) or os.path.getsize(SRC_CSV) == 0:
        print("[INFO] No source data yet.")
        return

    # Read with pandas, optionally tail last window
    usecols = list(range(len(TRAFFIC_COLS)))
    df = pd.read_csv(SRC_CSV, usecols=usecols, names=TRAFFIC_COLS, header=0)
    if window is not None and len(df) > window:
        df = df.tail(window).copy()
    total = 0
    for i in range(0, len(df), BATCH_ROWS):
        batch = df.iloc[i:i+BATCH_ROWS].copy()
        X = df_to_features(batch)
        p_cnn, p_rf, p_final, pred = batch_predict(cnn, embed_model, rf, X)
        # Align output rows to n (in case of rare truncation)
        n = len(p_final)
        append_out(batch.iloc[:n], X[:n], p_cnn[:n], p_rf[:n], p_final, pred)
        total += n
    print(f"[INFO] wrote {total} rows -> {os.path.basename(DEST_CSV)}")

def run_live():
    """Tail SRC_CSV and append results continuously."""
    ensure_dest_header()
    pos = os.path.getsize(SRC_CSV) if os.path.exists(SRC_CSV) else 0
    print(f"[INFO] Watching {SRC_CSV} → {DEST_CSV} (Ctrl+C to stop)")

    while True:
        try:
            size = os.path.getsize(SRC_CSV)
            if size <= pos:
                time.sleep(POLL_SEC); continue

            with open(SRC_CSV, "rb") as f:
                f.seek(pos)
                chunk = f.read(size - pos)
                pos = size

            s = chunk.decode("utf-8", errors="ignore")
            if not s.endswith("\n") and "\n" in s:
                s = s[:s.rfind("\n")+1]
                pos = size - (len(chunk) - len(s.encode("utf-8")))
            if not s.strip():
                time.sleep(POLL_SEC); continue

            df = pd.read_csv(io.StringIO(s), header=None)
            if df.shape[1] < len(TRAFFIC_COLS):
                continue
            df = df.iloc[:, :len(TRAFFIC_COLS)]
            df.columns = TRAFFIC_COLS

            wrote = 0
            for i in range(0, len(df), BATCH_ROWS):
                batch = df.iloc[i:i+BATCH_ROWS].copy()
                X = df_to_features(batch)
                p_cnn, p_rf, p_final, pred = batch_predict(cnn, embed_model, rf, X)
                n = len(p_final)
                append_out(batch.iloc[:n], X[:n], p_cnn[:n], p_rf[:n], p_final, pred)
                wrote += n
            if wrote:
                print(f"[INFO] wrote {wrote} rows -> {os.path.basename(DEST_CSV)}")
            time.sleep(POLL_SEC)

        except KeyboardInterrupt:
            print("\n[INFO] Stopped.")
            break
        except Exception as e:
            print("[WARN]", e)
            time.sleep(POLL_SEC)

if __name__ == "__main__":
    print("[INFO] Loading CNN + RF...")
    cnn = load_model(CNN_PATH)
    try:
        out = cnn.get_layer("embed").output
        print("[INFO] Using named layer 'embed'")
    except Exception:
        out = cnn.layers[-2].output
        print("[INFO] Using penultimate layer")
    embed_model = Model(inputs=cnn.input, outputs=out)
    rf = joblib.load(RF_PATH)
    print("[INFO] Models loaded.")

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["once","live"], default="live")
    ap.add_argument("--window", type=int, default=None, help="rows to backfill in once mode")
    args = ap.parse_args()

    if args.mode == "once":
        run_once(args.window)
    else:
        run_live()