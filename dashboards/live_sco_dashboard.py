#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Live SOC Dashboard (robust, auto-refresh, metrics)
# pip install dash plotly pandas numpy pyarrow scikit-learn

import os
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve, auc, confusion_matrix

# ---------- paths / knobs ----------
SHAP_PATH   = "/home/suresh/traffic_logs/shap_recent.parquet"
N_TAIL      = 500        # rows to consider for KPIs/plots
REFRESH_MS  = 2000       # auto-refresh interval
ROLL_SEC    = 30         # rolling PPS window
LAST_SEC    = 5          # "packets last 5s" window

# ---------- data loader (robust) ----------
GT_CANDIDATES = ["y_true","label","y","is_attack","attack","gt","target","truth"]

def load_shap(n_tail=N_TAIL) -> pd.DataFrame:
    try:
        if not os.path.exists(SHAP_PATH) or os.path.getsize(SHAP_PATH) == 0:
            return pd.DataFrame()
        df = pd.read_parquet(SHAP_PATH)  # needs pyarrow

        # fallback: if prob1 is missing/all-zero, use model scores
        if "prob1_model" in df.columns:
            p = pd.to_numeric(df.get("prob1", np.nan), errors="coerce").fillna(0)
            if p.max() == 0 and p.min() == 0:
                df["prob1"] = pd.to_numeric(df["prob1_model"], errors="coerce")

        # ensure required columns exist with safe dtypes
        for c in ["ts", "prob1", "pred", "eth_type", "ip_proto"]:
            if c not in df.columns:
                df[c] = np.nan
        df["ts"]    = pd.to_numeric(df["ts"], errors="coerce")
        df["prob1"] = pd.to_numeric(df["prob1"], errors="coerce").fillna(0.0)
        df["pred"]  = pd.to_numeric(df["pred"],  errors="coerce").fillna(0).astype(int)

        # detect ground truth if present
        ycol = next((c for c in GT_CANDIDATES if c in df.columns), None)
        if ycol:
            df["y_true"] = pd.to_numeric(df[ycol], errors="coerce").round().fillna(0).astype(int)
        else:
            df["y_true"] = np.nan

        df = df.dropna(subset=["ts"]).tail(n_tail).reset_index(drop=True)
        return df
    except Exception as e:
        print("load_shap error:", e)
        return pd.DataFrame()

# ---------- helpers ----------
def empty_fig(title=""):
    fig = go.Figure()
    fig.update_layout(template="plotly_dark", title=title, height=260,
                      margin=dict(l=20,r=20,t=40,b=20))
    return fig

def kpi_text(value):
    return html.Div(style={"fontSize":"24px", "fontWeight":"600"}, children=str(value))

def ipv_label(eth_type):
    if pd.isna(eth_type): return "Unknown"
    v = int(eth_type)
    return "IPv4" if v == 2048 else ("IPv6" if v == 34525 else "Other")

def proto_label(p):
    try:
        p = int(p)
        return {6:"TCP", 17:"UDP", 1:"ICMPv4", 58:"ICMPv6"}.get(p, str(p))
    except: return "Unknown"

def attack_mask(df: pd.DataFrame, thr: float, src: str):
    """
    Decide what counts as 'attack'.
    Returns (boolean_mask, used_src_string) where used_src_string ∈ {'prob','pred','ytrue'}.
    """
    thr = float(thr)
    src = (src or "auto").lower()
    p = df["prob1"].astype(float)

    def has_signal(x: pd.Series) -> bool:
        # any variation and not all ~0
        try:
            return (np.nanmax(x) - np.nanmin(x)) > 1e-9 and not np.allclose(x.fillna(0.0), 0.0)
        except Exception:
            return False

    if src == "auto":
        if has_signal(p):
            return (p >= thr, "prob")
        if "pred" in df.columns:
            return (df["pred"].astype(int) == 1, "pred")
        if "y_true" in df.columns and not df["y_true"].isna().all():
            return (df["y_true"].astype(int) == 1, "ytrue")
        return (p >= thr, "prob")

    if src == "prob":
        return (p >= thr, "prob")
    if src == "pred" and "pred" in df.columns:
        return (df["pred"].astype(int) == 1, "pred")
    if src == "ytrue" and "y_true" in df.columns and not df["y_true"].isna().all():
        return (df["y_true"].astype(int) == 1, "ytrue")

    # fallback
    return (p >= thr, "prob")

# ---------- app ----------
app = Dash(__name__)
app.title = "Live SOC Dashboard"
dark_bg = {"backgroundColor":"#0f1217", "color":"#e8eef7"}
card_style = {
    "backgroundColor":"#171b22", "borderRadius":"16px", "padding":"16px",
    "boxShadow":"0 2px 8px rgba(0,0,0,.3)", "height":"120px",
    "display":"flex", "flexDirection":"column", "justifyContent":"space-between"
}

app.layout = html.Div(style={**dark_bg, "minHeight":"100vh", "padding":"16px"}, children=[
    html.H2("Live SOC Dashboard", style={"marginBottom":"8px"}),

    # KPIs
    html.Div(style={"display":"grid", "gridTemplateColumns":"repeat(4, 1fr)", "gap":"12px"}, children=[
        html.Div(id="kpi-last5",   style=card_style, children=[html.Div("Packets (last 5s)"), kpi_text("—")]),
        html.Div(id="kpi-pps",     style=card_style, children=[html.Div(f"Rolling PPS (window {ROLL_SEC}s)"), kpi_text("—")]),
        html.Div(id="kpi-attack",  style=card_style, children=[html.Div("Attack %"), kpi_text("—")]),
        html.Div(id="kpi-ipver",   style=card_style, children=[html.Div("IPv4 / IPv6"), kpi_text("—")]),
    ]),

    html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"12px", "marginTop":"12px"}, children=[
        html.Div(style=card_style, children=[
            html.Div("Protocols"),
            dcc.Graph(id="proto-fig", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"260px"})
        ]),
        html.Div(style=card_style, children=[
            html.Div("PPS (last 2 min)"),
            dcc.Graph(id="pps-fig", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"260px"})
        ]),
    ]),

    # Controls
    html.Div(
        style={"display":"flex", "alignItems":"center", "gap":"16px", "marginTop":"8px", "flexWrap":"wrap"},
        children=[
            html.Div("Decision Threshold", style={"minWidth":"150px"}),
            html.Div(
                dcc.Slider(
                    id="thr", min=0.1, max=0.99, step=0.01, value=0.60,
                    marks=None, tooltip={"always_visible": True, "placement": "top"},
                    updatemode="drag",
                ),
                style={"flex": "1", "minWidth":"280px"}
            ),
            html.Div("Attack Source", style={"minWidth":"120px"}),
            dcc.RadioItems(
                id="attack_src",
                options=[
                    {"label": "Prob ≥ thr", "value": "prob"},
                    {"label": "Saved pred", "value": "pred"},
                    {"label": "Ground truth", "value": "ytrue"},
                    {"label": "Auto", "value": "auto"},
                ],
                value="auto",
                inline=True,
            ),
            html.Div("Select Packet (tail index)"),
            dcc.Input(id="tail_idx", type="number", min=0, step=1, value=0, style={"width":"100px"}),
        ],
    ),

    # SHAP per-packet + meta
    html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"12px", "marginTop":"12px"}, children=[
        html.Div(style=card_style, children=[
            html.Div("Top SHAP Features (selected packet)"),
            dcc.Graph(id="shap-bar", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"320px"})
        ]),
        html.Div(style=card_style, children=[
            html.Div("Packet Meta"),
            html.Pre(id="pkt-meta", style={"whiteSpace":"pre-wrap", "fontSize":"13px"})
        ]),
    ]),

    # Global SHAP + recent table
    html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"12px", "marginTop":"12px"}, children=[
        html.Div(style=card_style, children=[
            html.Div("Global Feature Importance (mean |SHAP| over tail)"),
            dcc.Graph(id="global-shap", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"320px"})
        ]),
        html.Div(style=card_style, children=[
            html.Div("Recent Packets (tail 20)"),
            dcc.Graph(id="recent-table", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"320px"})
        ]),
    ]),

    # ROC + confusion
    html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"12px", "marginTop":"12px"}, children=[
        html.Div(style=card_style, children=[
            html.Div("ROC (requires ground truth)"),
            dcc.Graph(id="roc-fig", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"320px"})
        ]),
        html.Div(style=card_style, children=[
            html.Div("Confusion Matrix (uses threshold)"),
            dcc.Graph(id="cm-fig", figure=empty_fig(), config={"displayModeBar": False}, style={"height":"320px"})
        ]),
    ]),

    dcc.Interval(id="tick", interval=REFRESH_MS, n_intervals=0),
])

# ---------- callbacks: KPIs ----------
@app.callback(
    Output("kpi-last5",  "children"),
    Output("kpi-pps",    "children"),
    Output("kpi-attack", "children"),
    Output("kpi-ipver",  "children"),
    Output("proto-fig",  "figure"),
    Output("pps-fig",    "figure"),
    Input("tick", "n_intervals"),
    State("thr", "value"),
    State("attack_src", "value"),
)
def refresh_kpis(_n, thr, attack_src):
    df = load_shap()
    def pack(card_title, value):
        return [html.Div(card_title), kpi_text(value)]
    if df.empty:
        return (pack("Packets (last 5s)", "—"),
                pack(f"Rolling PPS (window {ROLL_SEC}s)", "—"),
                pack("Attack %", "—"),
                pack("IPv4 / IPv6", "—"),
                empty_fig("Protocols"),
                empty_fig("PPS"))

    tmax = df["ts"].max()
    last5 = df[df["ts"] >= tmax - LAST_SEC]
    last_roll = df[df["ts"] >= tmax - ROLL_SEC]

    # Attack % from selected/auto source
    mask, used_src = attack_mask(df, thr, attack_src)
    k_attack = round(100.0 * mask.mean(), 1)

    # KPIs
    k_last5 = int(len(last5))
    duration = max(1.0, last_roll["ts"].max() - last_roll["ts"].min()) if len(last_roll) else 1.0
    k_pps   = round(len(last_roll) / duration, 2) if len(last_roll) else 0.0

    # IPv4/IPv6 split (by eth_type)
    ip_counts = df["eth_type"].apply(ipv_label).value_counts()
    v4 = int(ip_counts.get("IPv4", 0)); v6 = int(ip_counts.get("IPv6", 0))
    k_ipver = f"{v4} / {v6}"

    # Protocol distribution
    proto_series = df["ip_proto"].apply(proto_label).value_counts().sort_values(ascending=False)
    proto_fig = px.bar(x=proto_series.index, y=proto_series.values, title="Protocol counts")
    proto_fig.update_layout(template="plotly_dark", height=260, margin=dict(l=20,r=20,t=40,b=10))
    proto_fig.update_xaxes(title=""); proto_fig.update_yaxes(title="count")

    # PPS timeline
    t0 = max(tmax - 120, df["ts"].min())
    bins = np.arange(t0, tmax + 1)
    hist, edges = np.histogram(df["ts"].values, bins=bins)
    pps_fig = go.Figure(go.Scatter(x=edges[:-1], y=hist, mode="lines"))
    pps_fig.update_layout(template="plotly_dark", title="Packets per second", height=260,
                          margin=dict(l=20,r=20,t=40,b=10), xaxis_title="epoch sec", yaxis_title="pps")

    return (pack("Packets (last 5s)", k_last5),
            pack(f"Rolling PPS (window {ROLL_SEC}s)", k_pps),
            pack("Attack %", f"{k_attack}% ({used_src})"),
            pack("IPv4 / IPv6", k_ipver),
            proto_fig, pps_fig)

# ---------- per-packet SHAP ----------
@app.callback(
    Output("shap-bar", "figure"),
    Output("pkt-meta", "children"),
    Input("tick", "n_intervals"),
    Input("tail_idx", "value"),
    State("thr", "value"),
)
def refresh_shap(_n, tail_idx, thr):
    df = load_shap()
    if df.empty:
        return empty_fig("Top SHAP Features (selected packet)"), "No data yet."
    i = int(max(0, tail_idx or 0)); i = min(i, len(df) - 1)
    row = df.iloc[-1 - i]
    feat_cols = [c for c in df.columns if not c.startswith("shap_") and c not in ("ts","prob1","pred","y_true")]
    shap_cols = [f"shap_{c}" for c in feat_cols if f"shap_{c}" in df.columns]
    if not shap_cols:
        return empty_fig("Top SHAP Features (selected packet)"), "No SHAP columns found."
    shap_vals = row[shap_cols].astype(float).values
    feat_names = [c.replace("shap_", "") for c in shap_cols]
    topk = min(12, len(shap_vals))
    order = np.argsort(np.abs(shap_vals))[-topk:]
    bar = go.Figure(go.Bar(x=shap_vals[order], y=[feat_names[j] for j in order], orientation="h"))
    bar.update_layout(template="plotly_dark", height=320, margin=dict(l=80,r=20,t=40,b=20),
                      title="Top SHAP (higher → more influence toward class 1)")
    pred_dyn = int(float(row.get("prob1", 0.0)) >= float(thr))
    meta = {
        "ts": float(row.get("ts", np.nan)),
        "prob1": float(row.get("prob1", 0.0)),
        "pred(saved)": int(row.get("pred", 0)),
        f"pred(thr={thr})": pred_dyn,
        "eth_type": row.get("eth_type", "NaN"),
        "ip_proto": row.get("ip_proto", "NaN"),
    }
    meta_lines = "\n".join([f"{k}: {v}" for k,v in meta.items()])
    return bar, meta_lines

# ---------- global SHAP + table ----------
@app.callback(
    Output("global-shap", "figure"),
    Output("recent-table", "figure"),
    Input("tick", "n_intervals"),
)
def update_global_and_table(_n):
    df = load_shap()
    if df.empty:
        return empty_fig("Global Feature Importance"), empty_fig("Recent Packets")
    feat_cols = [c for c in df.columns if not c.startswith("shap_") and c not in ("ts","prob1","pred","y_true")]
    shap_cols = [f"shap_{c}" for c in feat_cols if f"shap_{c}" in df.columns]
    if not shap_cols:
        return empty_fig("Global Feature Importance"), empty_fig("Recent Packets")
    mean_abs = df[shap_cols].abs().mean().sort_values(ascending=True)
    names = [c.replace("shap_", "") for c in mean_abs.index]
    gbar = go.Figure(go.Bar(x=mean_abs.values[-12:], y=names[-12:], orientation="h"))
    gbar.update_layout(template="plotly_dark", height=320, margin=dict(l=120,r=20,t=40,b=20),
                       title="Global Feature Importance (top 12)")
    cols = [c for c in ["ts","eth_type","ip_proto","in_port","src_port","dst_port","length","prob1","pred"] if c in df.columns]
    tail = df.tail(20)[cols].copy()
    if "ts" in tail: tail["ts"] = tail["ts"].round(3)
    if "prob1" in tail: tail["prob1"] = tail["prob1"].round(3)
    table = go.Figure(data=[go.Table(
        header=dict(values=cols, fill_color="#2a2f3a", font=dict(color="white"), align="left"),
        cells=dict(values=[tail[c] for c in cols], fill_color="#12161d", align="left")
    )])
    table.update_layout(template="plotly_dark", height=320, margin=dict(l=10,r=10,t=40,b=10),
                        title="Recent Packets (tail 20)")
    return gbar, table

# ---------- ROC + confusion ----------
@app.callback(
    Output("roc-fig", "figure"),
    Output("cm-fig",  "figure"),
    Input("tick", "n_intervals"),
    State("thr", "value"),
)
def update_roc_cm(_n, thr):
    df = load_shap()
    if df.empty or df["y_true"].isna().all():
        fig1 = empty_fig("ROC — ground truth not found")
        fig2 = empty_fig("Confusion — ground truth not found")
        return fig1, fig2

    y_true = df["y_true"].astype(int).values
    y_score = df["prob1"].astype(float).values
    if len(np.unique(y_true)) < 2:
        return empty_fig("ROC — need both classes"), empty_fig("Confusion — need both classes")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_val = auc(fpr, tpr)
    roc = go.Figure()
    roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC AUC={auc_val:.3f}"))
    roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="chance", line=dict(dash="dash")))
    roc.update_layout(template="plotly_dark", title="ROC Curve (tail window)",
                      height=320, margin=dict(l=40,r=20,t=40,b=40),
                      xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")

    thr = float(thr)
    y_pred = (y_score >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    cm_fig = go.Figure(data=go.Heatmap(z=cm, x=["Pred 0","Pred 1"], y=["True 0","True 1"],
                                       text=cm, texttemplate="%{text}", colorscale="Blues"))
    cm_fig.update_layout(template="plotly_dark", title=f"Confusion Matrix @ thr={thr:.2f}",
                         height=320, margin=dict(l=60,r=20,t=40,b=20))
    return roc, cm_fig

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)