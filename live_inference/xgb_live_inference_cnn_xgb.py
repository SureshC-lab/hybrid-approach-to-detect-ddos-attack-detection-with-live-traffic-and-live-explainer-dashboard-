#!/usr/bin/env python3
# Live inference: live_traffic.csv -> scaler -> CNN(prob + embeddings) -> XGB(prob) -> blend -> predictions.csv

import os, time, argparse, numpy as np, pandas as pd, joblib, warnings
from typing import Optional
from tensorflow.keras.models import load_model, Model

# ===== Default paths (overridable via CLI) =====
LOG_DIR   = "/home/suresh/traffic_logs"
XGB_DIR   = os.path.join(LOG_DIR, "xgb_logs")
os.makedirs(XGB_DIR, exist_ok=True)

SRC_CSV   = os.path.join(XGB_DIR, "live_traffic.csv")   # produced by POX
OUT_CSV   = os.path.join(XGB_DIR, "predictions.csv")    # sink for dashboard/SHAP

MODEL_DIR = "/home/suresh/explainer_dashboard/models"
SCALER    = os.path.join(MODEL_DIR, "train_scaler.joblib")
CNN_PATH  = os.path.join(MODEL_DIR, "best_low_overfit_cnn_model.h5")
# Default to JSON booster (version-agnostic). You can pass --xgb to override.
XGB_PATH  = os.path.join(MODEL_DIR, "final_hybrid_cnn_xgb_model.json")

# ===== 18 model features (no label) =====
FEATURES18 = [
    "Pairflow","bytecount","byteperflow","dt","dur","dur_nsec","flows",
    "packetins","pktcount","pktperflow","pktrate","rx_bytes","tot_dur",
    "tx_bytes","tx_kbps","Protocol_ICMP","Protocol_TCP","Protocol_UDP"
]
# Some models were trained WITHOUT Pairflow (17 cols). Support both.
FEATURES17 = [f for f in FEATURES18 if f != "Pairflow"]

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)

def ensure_out_header():
    if not os.path.exists(OUT_CSV) or os.path.getsize(OUT_CSV) == 0:
        cols = FEATURES18 + ["prob1_cnn","prob1_xgb","prob1","pred","model"]
        pd.DataFrame(columns=cols).to_csv(OUT_CSV, index=False)

def _check_exists(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label} at {path}")

def load_xgb_any(path):
    """
    Prefer raw Booster when a JSON/UBJ is supplied; fall back to sklearn pickle.
    Returns dict {'kind': 'booster'|'sklearn', 'obj': model_or_booster}
    """
    import xgboost as xgb
    ext = os.path.splitext(path)[1].lower()
    if ext in (".json", ".ubj"):
        booster = xgb.Booster()
        booster.load_model(path)
        return {"kind": "booster", "obj": booster}
    # else: try sklearn pickle
    try:
        obj = joblib.load(path)
        # tiny compat shim for very old pickles
        try:
            getattr(obj, "use_label_encoder")
        except Exception:
            try:
                setattr(obj, "use_label_encoder", False)
            except Exception:
                pass
        be = getattr(obj, "base_estimator_", None)
        if be is not None:
            try:
                getattr(be, "use_label_encoder")
            except Exception:
                try:
                    setattr(be, "use_label_encoder", False)
                except Exception:
                    pass
        return {"kind": "sklearn", "obj": obj}
    except Exception:
        raise RuntimeError(
            f"Could not load XGBoost model at {path}. "
            f"If this is a pickle from another version, export it to JSON in the training env."
        )

def load_models():
    _check_exists(SCALER, "scaler")
    _check_exists(CNN_PATH, "CNN")
    _check_exists(XGB_PATH, "XGB")

    scaler = joblib.load(SCALER)

    cnn = load_model(CNN_PATH)
    try:
        emb_out = cnn.get_layer("embed").output
    except Exception:
        emb_out = cnn.layers[-2].output
    embed_model = Model(inputs=cnn.input, outputs=emb_out)

    xgb_any = load_xgb_any(XGB_PATH)  # {'kind':..., 'obj':...}
    return scaler, cnn, embed_model, xgb_any

def _as_series(val, n, idx):
    return val if isinstance(val, pd.Series) else pd.Series([val] * n, index=idx)

def _hash_pairflow(series):
    h = pd.util.hash_pandas_object(series.astype(str), index=False).astype("int64")
    return h.astype("float64")

def to_model_features(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    out = pd.DataFrame(index=df.index)

    # L4 one-hots (ICMPv4=1 or v6=58)
    proto = pd.to_numeric(_as_series(df.get("ip_proto", 0), n, df.index), errors="coerce").fillna(0).astype(int)
    out["Protocol_TCP"]  = (proto == 6).astype(float)
    out["Protocol_UDP"]  = (proto == 17).astype(float)
    out["Protocol_ICMP"] = ((proto == 1) | (proto == 58)).astype(float)

    # Pairflow
    if "Pairflow" in df.columns:
        out["Pairflow"] = pd.to_numeric(df["Pairflow"], errors="coerce").fillna(0.0)
    else:
        combo = (
            _as_series(df.get("src_ip", "0"), n, df.index).astype(str) + ":" +
            _as_series(df.get("src_port", 0),  n, df.index).astype(str) + "-" +
            _as_series(df.get("dst_ip", "0"), n, df.index).astype(str) + ":" +
            _as_series(df.get("dst_port", 0), n, df.index).astype(str)
        )
        out["Pairflow"] = _hash_pairflow(combo)

    # Byte-ish + counters
    length = pd.to_numeric(_as_series(df.get("length", 0), n, df.index), errors="coerce").fillna(0.0)
    out["bytecount"]   = pd.to_numeric(_as_series(df.get("bytecount",   length), n, df.index), errors="coerce").fillna(0.0)
    out["byteperflow"] = pd.to_numeric(_as_series(df.get("byteperflow", length), n, df.index), errors="coerce").fillna(0.0)

    defaults = {
        "dt": 0.0, "dur": 0.0, "dur_nsec": 0.0, "flows": 1.0, "packetins": 1.0,
        "pktcount": 1.0, "pktperflow": 1.0, "pktrate": 0.0, "rx_bytes": 0.0,
        "tot_dur": 0.0, "tx_bytes": 0.0, "tx_kbps": 0.0
    }
    for name, fb in defaults.items():
        out[name] = pd.to_numeric(_as_series(df.get(name, fb), n, df.index), errors="coerce").fillna(float(fb))

    out = out.reindex(columns=FEATURES18)
    for c in FEATURES18:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out

def scale_for_model(df_feat: pd.DataFrame, scaler):
    """
    Returns:
      scaled18: np.ndarray shape (N,18) for FEATURES18
      scaled17: np.ndarray shape (N,17) for FEATURES17 (no Pairflow)
      scaled_df: pd.DataFrame of the scaler's full output when names exist
    Handles scalers fit with 19 columns (incl. 'label') and case differences.
    """
    names = list(getattr(scaler, "feature_names_in_", []))
    if names:
        tmp = df_feat.copy()
        if "label" in [n.lower() for n in names] and "label" not in {c.lower() for c in tmp.columns}:
            tmp["label"] = 0.0
        want = []
        lower_tmp = {c.lower(): c for c in tmp.columns}
        for nm in names:
            src = lower_tmp.get(nm.lower())
            if src is None:
                tmp[nm] = 0.0
                want.append(nm)
            else:
                if src != nm:
                    tmp[nm] = tmp[src]
                want.append(nm)
        tmp = tmp[want]
        scaled_all = scaler.transform(tmp)
        scaled_df  = pd.DataFrame(scaled_all, columns=want, index=df_feat.index)

        def pull(cols):
            lc_map = {c.lower(): c for c in scaled_df.columns}
            pick = []
            for f in cols:
                col = lc_map.get(f.lower())
                if col is None:
                    scaled_df[f] = 0.0
                    col = f
                pick.append(col)
            return scaled_df[pick].values

        return pull(FEATURES18), pull(FEATURES17), scaled_df
    else:
        scaled18 = scaler.transform(df_feat[FEATURES18].values)
        idx = [FEATURES18.index(c) for c in FEATURES17]
        scaled17 = scaled18[:, idx]
        return scaled18, scaled17, None

# One-time info banner
_info_printed = False
def _log_once(msg):
    global _info_printed
    if not _info_printed:
        print(msg)
        _info_printed = True

def infer_block(model_pack, df_feat: pd.DataFrame, alpha: float) -> pd.DataFrame:
    import xgboost as xgb

    scaler, cnn, embed_model, xgb_any = model_pack

    scaled18, scaled17, _ = scale_for_model(df_feat, scaler)

    # ----- CNN probability (handle [N,2] or [N,1]) -----
    probs_cnn = cnn.predict(scaled18, batch_size=1024, verbose=0)
    if probs_cnn.ndim == 2 and probs_cnn.shape[1] > 1:
        prob1_cnn = probs_cnn[:, 1]
    else:
        prob1_cnn = probs_cnn.reshape(-1)

    # Embeddings (always from 18-col scaled input)
    E = embed_model.predict(scaled18, batch_size=1024, verbose=0)

    # ----- XGB probability -----
    if xgb_any["kind"] == "booster":
        booster = xgb_any["obj"]
        nf = booster.num_features()
        if nf == scaled18.shape[1]:
            Xx = scaled18
            _log_once("[XGB] using 18 tabular features")
        elif nf == scaled17.shape[1]:
            Xx = scaled17
            _log_once("[XGB] using 17 tabular features (no Pairflow)")
        elif nf == E.shape[1]:
            Xx = E
            _log_once("[XGB] using CNN embeddings")
        else:
            Xx = scaled18
            _log_once(f"[XGB] fallback -> 18 tabular (model expects {nf})")

        # Build DMatrix with the feature names the booster expects (if known)
        fn = getattr(booster, "feature_names", None)
        if fn is not None and len(fn) == Xx.shape[1]:
            dm = xgb.DMatrix(pd.DataFrame(Xx, columns=fn))
        else:
            dm = xgb.DMatrix(Xx)
        prob1_xgb = booster.predict(dm)

    else:
        # sklearn wrapper (rare here if you pass JSON)
        clf = xgb_any["obj"]
        nfi = getattr(clf, "n_features_in_", None)
        if nfi == scaled18.shape[1]:
            Xx = scaled18
            _log_once("[XGB] sklearn: using 18 tabular features")
        elif nfi == scaled17.shape[1]:
            Xx = scaled17
            _log_once("[XGB] sklearn: using 17 tabular features")
        elif nfi == E.shape[1]:
            Xx = E
            _log_once("[XGB] sklearn: using CNN embeddings")
        else:
            Xx = scaled18
            _log_once(f"[XGB] sklearn: fallback -> 18 tabular (n_features_in_={nfi})")
        if hasattr(clf, "predict_proba"):
            prob1_xgb = clf.predict_proba(Xx)[:, 1]
        else:
            prob1_xgb = clf.predict(Xx)  # already prob for binary:logistic

    # ----- Align lengths to avoid broadcasting issues -----
    if len(prob1_cnn) != len(prob1_xgb):
        n = min(len(prob1_cnn), len(prob1_xgb))
        _log_once(f"[WARN] size mismatch cnn={len(prob1_cnn)} xgb={len(prob1_xgb)}; truncating to {n}")
        prob1_cnn = prob1_cnn[:n]
        prob1_xgb = prob1_xgb[:n]
        df_feat   = df_feat.iloc[:n].copy()

    # Blend + pred
    prob1 = alpha * prob1_cnn + (1.0 - alpha) * prob1_xgb
    pred  = (prob1 >= 0.5).astype(int)

    out = df_feat.copy()
    out["prob1_cnn"] = prob1_cnn
    out["prob1_xgb"] = prob1_xgb
    out["prob1"]     = prob1
    out["pred"]      = pred
    out["model"]     = "cnn+xgb"
    return out

def run_once(window: Optional[int], alpha: float):
    ensure_out_header()
    model_pack = load_models()
    df = pd.read_csv(SRC_CSV, low_memory=False)
    if window:
        df = df.tail(window)
    df_feat = to_model_features(df)
    if len(df_feat) == 0:
        print("[INFO] No rows to process.")
        return
    out = infer_block(model_pack, df_feat, alpha)
    out.to_csv(OUT_CSV, index=False)
    print(f"[once] wrote {len(out)} rows → {OUT_CSV}")

def run_live(alpha: float):
    ensure_out_header()
    model_pack = load_models()
    last_n = 0
    print(f"[INFO] Live mode: watching {SRC_CSV} (Ctrl+C to stop)")
    while True:
        try:
            df = pd.read_csv(SRC_CSV, low_memory=False)
            n = len(df)
            if n > last_n:
                new_df = df.iloc[last_n:n].copy()
                df_feat = to_model_features(new_df)
                if len(df_feat):
                    out = infer_block(model_pack, df_feat, alpha)
                    out.to_csv(OUT_CSV, mode="a", header=False, index=False)
                    print(f"[+{len(out)}] appended → {OUT_CSV}")
                last_n = n
        except Exception as e:
            print("[WARN] live loop:", e)
        time.sleep(1.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live","once"], default="live")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--scaler", default=SCALER)
    ap.add_argument("--cnn",    default=CNN_PATH)
    ap.add_argument("--xgb",    default=XGB_PATH)
    args = ap.parse_args()
    SCALER, CNN_PATH, XGB_PATH = args.scaler, args.cnn, args.xgb

    if args.mode == "once":
        run_once(args.window, args.alpha)
    else:
        run_live(args.alpha)