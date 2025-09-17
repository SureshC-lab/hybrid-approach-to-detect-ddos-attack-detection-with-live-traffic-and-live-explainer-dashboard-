#!/usr/bin/env python3
import os
import io
import time
import argparse
import subprocess
import pandas as pd
import numpy as np

from dash import Dash, dcc, html, Input, Output, State, no_update
import plotly.express as px
import plotly.graph_objects as go

# ---------- CLI ----------
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="predictions.csv")
ap.add_argument("--shap", required=True, help="shap_recent.parquet")
ap.add_argument("--tail", type=int, default=5000, help="rows from end of predictions.csv")
ap.add_argument("--refresh_ms", type=int, default=1500)
ap.add_argument("--threshold", type=float, default=0.5)
args = ap.parse_args()

PRED_CSV = os.path.expanduser(args.src)
SHAP_PARQ = os.path.expanduser(args.shap)
TAIL_N = args.tail
REFRESH_MS = args.refresh_ms
DEFAULT_THRESH = float(args.threshold)

# ---------- Columns expected in predictions.csv ----------
FEATURE_COLS = [
    "Pairflow","bytecount","byteperflow","dt","dur","dur_nsec","flows",
    "packetins","pktcount","pktperflow","pktrate","rx_bytes","tot_dur",
    "tx_bytes","tx_kbps","Protocol_ICMP","Protocol_TCP","Protocol_UDP"
]
PRED_EXTRA = ["prob1_cnn","prob1_xgb","prob1","pred","model"]
ALL_COLS = FEATURE_COLS + PRED_EXTRA

# ---------- Helpers ----------
def read_header_line(path: str) -> bytes:
    """Read the first line (header) as raw bytes once."""
    with open(path, "rb") as f:
        return f.readline()

HEADER_BYTES = read_header_line(PRED_CSV)

def read_tail_csv(path: str, n: int) -> pd.DataFrame:
    """
    Efficiently read only the last n rows from a large CSV by calling `tail`.
    We prepend the cached header so pandas can parse with names.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=ALL_COLS)

    # Grab last n lines (no header) in bytes
    try:
        tail_bytes = subprocess.check_output(["tail", "-n", str(n), path])
    except subprocess.CalledProcessError:
        # file may be too small or momentarily unreadable
        return pd.DataFrame(columns=ALL_COLS)

    # Prepend header so pandas parses columns correctly
    buf = io.BytesIO(HEADER_BYTES + tail_bytes)
    try:
        df = pd.read_csv(buf, low_memory=False)
    except Exception:
        return pd.DataFrame(columns=ALL_COLS)

    # Ensure all columns exist even if some were missing
    for c in ALL_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # Minimal coercions
    df["prob1"] = pd.to_numeric(df["prob1"], errors="coerce")
    df["pred"]  = pd.to_numeric(df["pred"], errors="coerce").fillna(0).astype(int)
    return df

def read_shap_topk(path: str, k: int = 15) -> pd.DataFrame:
    """Read small SHAP parquet (mean |shap| per feature)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame({"feature": [], "mean_abs_shap": []})
    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return pd.DataFrame({"feature": [], "mean_abs_shap": []})

    # Expect columns like: feature, mean_abs_shap (or similar)
    # Try common names
    if "feature" not in df.columns:
        if "feat" in df.columns: df = df.rename(columns={"feat": "feature"})
        else: df["feature"] = df.index.astype(str)

    if "mean_abs_shap" not in df.columns:
        # Try to infer: take absolute value then mean across rows if needed
        # fallback to any column that looks right
        num_cols = [c for c in df.columns if c not in ("feature", )]
        if len(num_cols):
            vals = df[num_cols].abs().mean(axis=0).reset_index()
            vals.columns = ["feature", "mean_abs_shap"]
            df = vals
        else:
            df["mean_abs_shap"] = 0.0

    out = df[["feature", "mean_abs_shap"]].dropna()
    out = out.sort_values("mean_abs_shap", ascending=False).head(k)
    return out

def kpi_cards(df: pd.DataFrame, thresh: float):
    if df.empty:
        return 0, 0, 0, 0.0
    total = len(df)
    alerts = int((df["prob1"] >= thresh).sum())
    benign = total - alerts
    rate = (alerts / total) * 100.0
    avgp = float(df["prob1"].mean())
    return total, alerts, benign, rate, avgp

def empty_fig():
    fig = go.Figure()
    fig.update_layout(
        margin=dict(l=20, r=20, t=10, b=10),
        xaxis_title=None, yaxis_title=None
    )
    return fig

# ---------- App ----------
app = Dash("xgb_live_soc_dashboard")
app.title = "Hybrid CNN + XGB — Live SOC Dashboard"

app.layout = html.Div([
    html.H3("Hybrid CNN + XGB — Live SOC Dashboard"),
    html.Div("Watching predictions & SHAP from xgb_logs", style={"color":"#666"}),

    html.Div([
        html.Div([
            html.Label("Alert threshold"),
            dcc.Slider(0, 1, 0.01, value=DEFAULT_THRESH, id="thresh"),
        ], style={"flex":"2","paddingRight":"10px"}),

        html.Div([
            html.Label("Tail window (rows)"),
            dcc.Input(id="tail_rows", type="number", min=100, step=100, value=TAIL_N,
                      style={"width":"120px"})
        ], style={"flex":"1","paddingRight":"10px"}),

        html.Div([
            html.Label("Refresh (ms)"),
            dcc.Input(id="ref_ms", type="number", min=500, step=250, value=REFRESH_MS,
                      style={"width":"120px"})
        ], style={"flex":"1"}),
    ], style={"display":"flex","gap":"10px","marginTop":"10px","marginBottom":"12px"}),

    html.Div([
        html.Div([html.Div("Total rows", className="label"), html.H4(id="k_total")],
                 className="card"),
        html.Div([html.Div("Alerts", className="label"), html.H4(id="k_alerts")],
                 className="card"),
        html.Div([html.Div("Benign", className="label"), html.H4(id="k_benign")],
                 className="card"),
        html.Div([html.Div("Alert rate %", className="label"), html.H4(id="k_rate")],
                 className="card"),
        html.Div([html.Div("Avg prob", className="label"), html.H4(id="k_avgp")],
                 className="card"),
    ], style={"display":"grid","gridTemplateColumns":"repeat(5, 1fr)","gap":"12px"}),

    html.Div([
        dcc.Graph(id="g_prob_hist", style={"height":"280px"}),
        dcc.Graph(id="g_prob_time", style={"height":"280px"}),
        dcc.Graph(id="g_model_mix", style={"height":"280px"}),
    ], style={"display":"grid","gridTemplateColumns":"repeat(3, 1fr)","gap":"12px","marginTop":"8px"}),

    html.H4("Top features by |mean SHAP|"),
    dcc.Graph(id="g_shap", style={"height":"360px"}),

    html.H4("Recent alerts (highest probability first)"),
    dcc.Graph(id="g_recent", style={"height":"360px"}),

    dcc.Interval(id="tick", interval=REFRESH_MS, n_intervals=0)
], style={"padding":"16px"})

# ---------- Callbacks ----------
@app.callback(
    Output("k_total","children"),
    Output("k_alerts","children"),
    Output("k_benign","children"),
    Output("k_rate","children"),
    Output("k_avgp","children"),
    Output("g_prob_hist","figure"),
    Output("g_prob_time","figure"),
    Output("g_model_mix","figure"),
    Output("g_shap","figure"),
    Output("g_recent","figure"),
    Input("tick","n_intervals"),
    State("thresh","value"),
    State("tail_rows","value"),
)
def refresh(_n, thresh, tail_rows):
    tail_rows = int(tail_rows or TAIL_N)
    df = read_tail_csv(PRED_CSV, tail_rows)
    if df.empty:
        empty = ("0","0","0","0.0", empty_fig(), empty_fig(), empty_fig(), empty_fig(), empty_fig())
        # Fill five KPIs + five figs
        return "0","0","0","0.0","0.0", *empty[4:]

    total, alerts, benign, rate, avgp = kpi_cards(df, float(thresh))

    # Figures
    # 1) prob histogram
    try:
        fig_hist = px.histogram(df, x="prob1", nbins=30, title=None)
        fig_hist.update_layout(margin=dict(l=10,r=10,t=10,b=10))
    except Exception:
        fig_hist = empty_fig()

    # 2) prob over time (index as time proxy)
    try:
        fig_time = px.line(df.reset_index(drop=True), y="prob1", title=None)
        fig_time.update_layout(margin=dict(l=10,r=10,t=10,b=10))
    except Exception:
        fig_time = empty_fig()

    # 3) model mix
    try:
        fig_mix = px.histogram(df, x="model", title=None)
        fig_mix.update_layout(margin=dict(l=10,r=10,t=10,b=10))
    except Exception:
        fig_mix = empty_fig()

    # 4) SHAP top-k
    shap = read_shap_topk(SHAP_PARQ, k=15)
    try:
        fig_shap = px.bar(shap, x="mean_abs_shap", y="feature", orientation="h", title=None)
        fig_shap.update_layout(margin=dict(l=10,r=10,t=10,b=10), yaxis={"categoryorder":"total ascending"})
    except Exception:
        fig_shap = empty_fig()

    # 5) recent alerts
    try:
        alerts_df = df[df["prob1"] >= float(thresh)].copy()
        alerts_df = alerts_df.sort_values("prob1", ascending=False).head(50).reset_index(drop=True)
        if alerts_df.empty:
            fig_recent = empty_fig()
        else:
            fig_recent = px.scatter(alerts_df.reset_index(), x="index", y="prob1", hover_data=["model"], title=None)
            fig_recent.update_layout(margin=dict(l=10,r=10,t=10,b=10))
    except Exception:
        fig_recent = empty_fig()

    return (str(total), str(alerts), str(benign),
            f"{rate:.2f}", f"{avgp:.3f}",
            fig_hist, fig_time, fig_mix, fig_shap, fig_recent)

# ---------- Styles ----------
CARD_CSS = """
.card { background:#f7f7f9; border:1px solid #eee; border-radius:10px; padding:10px 14px; }
.card .label { color:#666; font-size:12px; margin-bottom:4px; }
"""

app.index_string = f"""
<!DOCTYPE html>
<html>
<head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{CARD_CSS}</style>
</head>
<body>
    {{%app_entry%}}
    <footer>
        {{%config%}}
        {{%scripts%}}
        {{%renderer%}}
    </footer>
</body>
</html>
"""

if __name__ == "__main__":
    # Dash 3.x
    app.run(host="0.0.0.0", port=8050)