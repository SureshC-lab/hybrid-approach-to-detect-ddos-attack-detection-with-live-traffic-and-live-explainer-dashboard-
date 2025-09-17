#!/usr/bin/env python3
import os, time, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# ---- constants ----
FEATURES18 = [
    "Pairflow","bytecount","byteperflow","dt","dur","dur_nsec","flows",
    "packetins","pktcount","pktperflow","pktrate","rx_bytes","tot_dur",
    "tx_bytes","tx_kbps","Protocol_ICMP","Protocol_TCP","Protocol_UDP"
]
FEATURES17 = [c for c in FEATURES18 if c != "Pairflow"]

def load_xgb_any(path):
    """
    Load the XGBoost model. Prefer raw Booster for JSON/UBJ.
    Returns dict {'kind': 'booster'|'sklearn', 'obj': model}
    """
    import joblib
    import xgboost as xgb
    ext = os.path.splitext(path)[1].lower()
    if ext in (".json", ".ubj"):
        booster = xgb.Booster()
        booster.load_model(path)
        return {"kind": "booster", "obj": booster}
    # fallback to sklearn pickle
    return {"kind": "sklearn", "obj": joblib.load(path)}

def _read_tail_csv(path, nrows=None):
    # simple, robust reader (whole file if small; ok for your sizes)
    df = pd.read_csv(path, low_memory=False)
    if nrows and len(df) > nrows:
        df = df.tail(nrows).copy()
    return df

def _features_available(df, cols):
    return all(c in df.columns for c in cols)

def compute_shap(df_feat, xgb_any):
    import shap
    import xgboost as xgb
    if xgb_any["kind"] == "booster":
        booster = xgb_any["obj"]
        expl = shap.TreeExplainer(booster)
        phi = expl.shap_values(df_feat)
        base = getattr(expl, "expected_value", None)
    else:
        # sklearn wrapper
        model = xgb_any["obj"]
        expl = shap.TreeExplainer(model)
        phi = expl.shap_values(df_feat)
        base = getattr(expl, "expected_value", None)

    # Handle older SHAP return types
    if isinstance(phi, (list, tuple)):
        # binary models sometimes return list [class0, class1]
        phi = phi[-1]
    phi = np.asarray(phi)

    mean_abs = np.abs(phi).mean(axis=0)
    out = pd.DataFrame({
        "feature": df_feat.columns,
        "mean_abs_shap": mean_abs
    }).sort_values("mean_abs_shap", ascending=False)
    out["expected_value"] = base if np.isscalar(base) else None
    return out

def run_once(args, xgb_any):
    if not os.path.exists(args.src):
        print(f"[WARN] src not found: {args.src}")
        return False
    df = _read_tail_csv(args.src, args.window)

    # pick 18 or 17 feature set based on booster.num_features()
    use_cols = None
    if xgb_any["kind"] == "booster":
        nf = xgb_any["obj"].num_features()
        if nf == len(FEATURES18) and _features_available(df, FEATURES18):
            use_cols = FEATURES18
            print("[SHAP] using 18 features (with Pairflow)")
        elif nf == len(FEATURES17) and _features_available(df, FEATURES17):
            use_cols = FEATURES17
            print("[SHAP] using 17 features (no Pairflow)")
        else:
            # last resort: choose whichever set is fully present and matches nf
            for cols in (FEATURES18, FEATURES17):
                if _features_available(df, cols) and nf == len(cols):
                    use_cols = cols
                    print(f"[SHAP] matched {len(cols)} features by availability")
                    break
    else:
        # sklearn: try 18 then 17
        if _features_available(df, FEATURES18):
            use_cols = FEATURES18
        elif _features_available(df, FEATURES17):
            use_cols = FEATURES17

    if use_cols is None:
        print("[WARN] Could not match model feature count with available columns.")
        print(f"       Model expects {getattr(xgb_any['obj'],'num_features',lambda: 'unknown')()}; "
              f"csv has {[c for c in df.columns if c in FEATURES18]}")
        return False

    df_feat = df[use_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    shap_summary = compute_shap(df_feat, xgb_any)
    # write compact parquet
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shap_summary.to_parquet(args.out, index=False)
    print(f"[SHAP] wrote {len(shap_summary)} feature scores -> {args.out}")
    return True

def run_live(args, xgb_any):
    last_mtime = None
    print(f"[INFO] Live SHAP: watching {args.src} (Ctrl+C to stop)")
    while True:
        try:
            mtime = os.path.getmtime(args.src) if os.path.exists(args.src) else None
            if mtime and mtime != last_mtime:
                ok = run_once(args, xgb_any)
                if ok:
                    last_mtime = mtime
        except Exception as e:
            print("[WARN] live loop:", e)
        time.sleep(1.0)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["live","once"], default="live")
    p.add_argument("--window", type=int, default=8000)
    p.add_argument("--src",  default=os.path.expanduser("~/traffic_logs/xgb_logs/predictions.csv"))
    p.add_argument("--out",  default=os.path.expanduser("~/traffic_logs/xgb_logs/shap_recent.parquet"))
    p.add_argument("--xgb",  default=os.path.expanduser("~/explainer_dashboard/models/final_hybrid_cnn_xgb_model.json"))
    args = p.parse_args()

    xgb_any = load_xgb_any(args.xgb)
    if args.mode == "once":
        run_once(args, xgb_any)
    else:
        run_live(args, xgb_any)

if __name__ == "__main__":
    main()