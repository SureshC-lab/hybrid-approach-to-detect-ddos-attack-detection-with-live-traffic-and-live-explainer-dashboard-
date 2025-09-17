#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid CNN+RF SOC dashboard (Dash)
- Reads:  /home/suresh/traffic_logs/rf_logs/predictions.csv
- Reads:  /home/suresh/traffic_logs/rf_logs/shap_recent.parquet  (optional)
- Shows:  totals, attack/normal, probability hist, arrivals, top SHAP features,
          and a recent events table.
"""

import os
import time
import math
import numpy as np
import pandas as pd

from dash import Dash, html, dcc, dash_table, Input, Output, callback_context
import plotly.express as px
import plotly.graph_objects as go

# ----------------------- Paths & config -----------------------
RF_DIR     = "/home/suresh/traffic_logs/rf_logs"
PRED_CSV   = os.path.join(RF_DIR, "predictions.csv")
SHAP_PQ    = os.path.join(RF_DIR, "shap_recent.parquet")

REFRESH_MS = 3000   # refresh every 3 seconds
TAIL_ROWS  = 50000  # how much to load each refresh (cap for speed)

# The 18 features (first 5 real + 13 padded) – used for display context.
FEAT_5  = ["eth_type","ip_proto","src_port","dst_port","length"]
PAD     = [f"f{i}" for i in range(6,19)]
FEAT_18 = FEAT_5 + PAD

# ----------------------- Utilities -----------------------
def load_predictions(tail=TAIL_ROWS) -> pd.DataFrame:
    if not os.path.exists(PRED_CSV) or os.path.getsize(PRED_CSV) == 0:
        return pd.DataFrame()
    # Only the columns we actually plot/use
    use = [
        "ts","dpid","in_port","eth_type","ip_proto",
        "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length",
        *FEAT_18, "model","prob1_cnn","prob1_rf","prob1","pred"
    ]
    # Some older rows might not have all columns; let pandas pick what exists
    df = pd.read_csv(PRED_CSV, usecols=lambda c: c in use)
    if len(df) > tail:
        df = df.tail(tail).copy()
    # ts to float seconds if possible
    with pd.option_context('mode.chained_assignment', None):
        try:
            df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
        except Exception:
            pass
    return df

def load_shap() -> pd.DataFrame:
    if not os.path.exists(SHAP_PQ) or os.path.getsize(SHAP_PQ) == 0:
        return pd.DataFrame()
    try:
        df = pd.read_parquet(SHAP_PQ)
        return df
    except Exception:
        # Graceful fallback
        return pd.DataFrame()

def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return dict(total=0, attacks=0, normals=0, atk_pct=0.0, last_ts=None, rate_pps=0.0)
    total   = len(df)
    attacks = int(df.get("pred", pd.Series(dtype=int)).fillna(0).astype(int).sum())
    normals = total - attacks
    atk_pct = (attacks / total * 100.0) if total > 0 else 0.0

    # packets/sec over the last minute (if ts available)
    pps = 0.0
    last_ts = None
    if "ts" in df.columns:
        ts = df["ts"].dropna().astype(float)
        if not ts.empty:
            last_ts = float(ts.iloc[-1])
            # use last 60 seconds window if possible
            window_start = last_ts - 60.0
            pps = (ts >= window_start).sum() / 60.0

    return dict(total=total, attacks=attacks, normals=normals, atk_pct=atk_pct, last_ts=last_ts, rate_pps=pps)

def prob_hist_fig(df: pd.DataFrame) -> go.Figure:
    if df.empty or "prob1" not in df.columns:
        fig = go.Figure()
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Probability (final) histogram")
        return fig
    fig = px.histogram(df, x="prob1", nbins=30, color="pred",
                       color_discrete_map={0:"#2ca02c", 1:"#d62728"},
                       category_orders={"pred":[0,1]},
                       labels={"pred":"class"})
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                      title="Final probability histogram (0=normal, 1=attack)")
    return fig

def arrivals_fig(df: pd.DataFrame) -> go.Figure:
    if df.empty or "ts" not in df.columns:
        fig = go.Figure()
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Arrivals per second")
        return fig
    s = df["ts"].dropna().astype(float)
    if s.empty:
        fig = go.Figure()
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Arrivals per second")
        return fig
    # group by 1-second bins
    bins = (s // 1).astype(int)
    cnt = bins.value_counts().sort_index()
    x = cnt.index.astype(float)
    y = cnt.values
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", name="pps"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                      title="Arrivals per second (tail window)")
    return fig

def shap_bar_fig(shap_df: pd.DataFrame, topk=15) -> go.Figure:
    """
    Expects shap_recent.parquet columns: sh_e0..sh_e{D-1} and abs_shap_sum.
    We plot mean|SHAP| per embedding dimension.
    """
    fig = go.Figure()
    if shap_df.empty:
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Top SHAP features (embeddings) — waiting for shap_recent.parquet")
        return fig

    sh_cols = [c for c in shap_df.columns if c.startswith("sh_e")]
    if not sh_cols:
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Top SHAP features (embeddings) — no sh_e* columns")
        return fig

    mean_abs = shap_df[sh_cols].abs().mean().sort_values(ascending=False)
    top = mean_abs.head(topk)
    fig = px.bar(x=top.index, y=top.values, labels={"x":"feature", "y":"mean(|SHAP|)"},
                 title=f"Top {len(top)} embedding features by mean(|SHAP|)")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
    return fig

def recent_table(df: pd.DataFrame, n=12) -> dash_table.DataTable:
    if df.empty:
        return dash_table.DataTable(data=[], columns=[{"name":"waiting for data", "id":"info"}],
                                    style_table={"height":"260px", "overflowY":"auto"},
                                    style_cell={"fontFamily":"Inter, sans-serif", "fontSize":"12px"})
    cols = ["ts","dpid","in_port","eth_type","ip_proto","src_port","dst_port","length","prob1","pred"]
    cols = [c for c in cols if c in df.columns]
    small = df.tail(n).copy()
    # round a bit for nicer view
    if "prob1" in small.columns:
        small["prob1"] = small["prob1"].astype(float).round(4)
    table = dash_table.DataTable(
        data=small[cols].to_dict("records"),
        columns=[{"name": c, "id": c} for c in cols],
        style_table={"height":"260px","overflowY":"auto"},
        style_cell={"padding":"6px", "fontFamily":"Inter, sans-serif", "fontSize":"12px"},
        style_header={"fontWeight":"bold"},
    )
    return table

# ----------------------- Dash app -----------------------
app = Dash(__name__, suppress_callback_exceptions=True)

# Inject CSS safely (no html.Style)
app.index_string = """
<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>Hybrid CNN+RF SOC Dashboard</title>
    {%favicon%}
    {%css%}
    <style>
    body{background:#f7f7fb;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
    .container{max-width:1200px;margin:24px auto;padding:0 12px}
    .row{display:grid;grid-template-columns:repeat(12,1fr);gap:12px;margin-bottom:12px}
    .card{background:#fff;border-radius:14px;padding:14px;box-shadow:0 6px 20px rgba(0,0,0,.08)}
    .span-12{grid-column:span 12}
    .span-6{grid-column:span 6}
    .span-4{grid-column:span 4}
    .kpi{display:flex;flex-direction:column}
    .kpi .label{color:#6b7280;font-size:12px}
    .kpi .value{font-weight:700;font-size:24px}
    .kpi .sub{color:#6b7280;font-size:12px}
    </style>
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>
"""

app.layout = html.Div(
    className="container",
    children=[
        html.Div(className="row",
                 children=[
                     html.Div(className="card span-12",
                              children=[html.H2("Hybrid CNN + RF — Live SOC Dashboard", style={"margin":"0"})])
                 ]),
        # KPIs
        html.Div(className="row",
                 children=[
                     html.Div(className="card span-4",
                              children=[
                                  html.Div(className="kpi",
                                           children=[
                                               html.Div("Total rows (tail window)", className="label"),
                                               html.Div(id="kpi-total", className="value"),
                                               html.Div(id="kpi-updated", className="sub")
                                           ])
                              ]),
                     html.Div(className="card span-4",
                              children=[
                                  html.Div(className="kpi",
                                           children=[
                                               html.Div("Attacks | Normals", className="label"),
                                               html.Div(id="kpi-classes", className="value"),
                                               html.Div(id="kpi-atk-pct", className="sub")
                                           ])
                              ]),
                     html.Div(className="card span-4",
                              children=[
                                  html.Div(className="kpi",
                                           children=[
                                               html.Div("Throughput (pkts/s, last 60s)", className="label"),
                                               html.Div(id="kpi-pps", className="value"),
                                               html.Div("based on timestamps in file", className="sub")
                                           ])
                              ]),
                 ]),
        # Charts: prob hist + arrivals
        html.Div(className="row",
                 children=[
                     html.Div(className="card span-6", children=[dcc.Graph(id="fig-prob")]),
                     html.Div(className="card span-6", children=[dcc.Graph(id="fig-arrivals")]),
                 ]),
        # SHAP bar + recent table
        html.Div(className="row",
                 children=[
                     html.Div(className="card span-6", children=[dcc.Graph(id="fig-shap")]),
                     html.Div(className="card span-6", children=[html.Div(id="tbl-recent")]),
                 ]),
        dcc.Interval(id="timer", interval=REFRESH_MS, n_intervals=0),
    ]
)

# ----------------------- Callbacks -----------------------
@app.callback(
    Output("kpi-total", "children"),
    Output("kpi-classes", "children"),
    Output("kpi-atk-pct", "children"),
    Output("kpi-pps", "children"),
    Output("kpi-updated", "children"),
    Output("fig-prob", "figure"),
    Output("fig-arrivals", "figure"),
    Output("fig-shap", "figure"),
    Output("tbl-recent", "children"),
    Input("timer", "n_intervals"),
)
def refresh(_):
    preds = load_predictions()
    shapdf = load_shap()

    s = summarize(preds)
    total, attacks, normals = s["total"], s["attacks"], s["normals"]
    atk_pct = f"{s['atk_pct']:.1f}%"
    pps = f"{s['rate_pps']:.2f}"
    updated = time.strftime("%H:%M:%S") + (" (no ts)" if s["last_ts"] is None else "")

    fig_prob     = prob_hist_fig(preds)
    fig_arrivals = arrivals_fig(preds)
    fig_shap     = shap_bar_fig(shapdf)
    table_recent = recent_table(preds)

    return (
        f"{total:,}",
        f"{attacks:,} | {normals:,}",
        f"attack share: {atk_pct}",
        pps,
        f"updated {updated}",
        fig_prob,
        fig_arrivals,
        fig_shap,
        table_recent,
    )

# ----------------------- Main -----------------------
if __name__ == "__main__":
    # Dash 3.x+
    app.run(host="0.0.0.0", port=8050, debug=False)