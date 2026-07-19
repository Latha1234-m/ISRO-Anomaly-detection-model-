"""Interactive Plotly visualizations for thermal anomaly analysis."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import FEATURE_COLUMNS, THEME


def _layout(fig, title: str):
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor=THEME["bg"],
        plot_bgcolor=THEME["surface"],
        font=dict(color=THEME["text"]),
        margin=dict(l=40, r=20, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def temperature_vs_time(df: pd.DataFrame, temp_col: str = "temp_sensor_1"):
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp")
    color = None
    if "prediction" in data.columns:
        color = "prediction"
    elif "is_anomaly" in data.columns:
        data["status"] = data["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
        color = "status"
    fig = px.line(
        data,
        x="timestamp",
        y=temp_col,
        color=color,
        markers=True,
        color_discrete_map={"Normal": THEME["success"], "Anomaly": THEME["danger"]},
    )
    return _layout(fig, f"Temperature vs Time ({temp_col})")


def sensor_comparison(df: pd.DataFrame, sample: int = 200):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    data = df[cols].head(sample)
    melted = data.reset_index(names="row").melt(
        id_vars="row", var_name="sensor", value_name="temperature"
    )
    fig = px.line(
        melted,
        x="row",
        y="temperature",
        color="sensor",
        markers=False,
    )
    return _layout(fig, "Sensor Comparison Chart")


def heatmap(df: pd.DataFrame, sample: int = 80):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    data = df[cols].head(sample)
    fig = px.imshow(
        data.T,
        aspect="auto",
        color_continuous_scale="Tealgrn",
        labels=dict(x="Sample", y="Sensor", color="Temp"),
    )
    return _layout(fig, "Thermal Sensor Heatmap")


def histogram(df: pd.DataFrame, column: str = "temp_sensor_1"):
    fig = px.histogram(df, x=column, nbins=30, color_discrete_sequence=[THEME["primary"]])
    return _layout(fig, f"Histogram — {column}")


def scatter_plot(
    df: pd.DataFrame,
    x: str = "temp_sensor_1",
    y: str = "battery_temp",
):
    data = df.copy()
    color = None
    if "prediction" in data.columns:
        color = "prediction"
    elif "is_anomaly" in data.columns:
        data["status"] = data["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
        color = "status"
    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        color_discrete_map={"Normal": THEME["success"], "Anomaly": THEME["danger"]},
        opacity=0.75,
    )
    return _layout(fig, f"Scatter Plot — {x} vs {y}")


def box_plot(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    melted = df[cols].melt(var_name="sensor", value_name="temperature")
    fig = px.box(melted, x="sensor", y="temperature", color_discrete_sequence=[THEME["primary"]])
    fig.update_xaxes(tickangle=30)
    return _layout(fig, "Box Plot — Sensor Distributions")


def correlation_matrix(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    corr = df[cols].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return _layout(fig, "Correlation Matrix")


def trend_analysis(df: pd.DataFrame, column: str = "temp_sensor_1", window: int = 10):
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp")
    data["rolling_mean"] = data[column].rolling(window=window, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data[column],
            mode="lines",
            name=column,
            line=dict(color=THEME["muted"], width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["rolling_mean"],
            mode="lines",
            name=f"{window}-pt trend",
            line=dict(color=THEME["primary"], width=3),
        )
    )
    return _layout(fig, f"Trend Analysis — {column}")


def feature_importance_chart(importance: dict[str, float]):
    items = sorted(importance.items(), key=lambda x: x[1])
    names = [i[0] for i in items]
    values = [i[1] for i in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=THEME["primary"],
        )
    )
    return _layout(fig, "Feature Importance")


def confusion_matrix_chart(cm: list[list[int]]):
    z = np.array(cm)
    fig = px.imshow(
        z,
        text_auto=True,
        color_continuous_scale="Teal",
        x=["Pred Normal", "Pred Anomaly"],
        y=["Actual Normal", "Actual Anomaly"],
    )
    return _layout(fig, "Confusion Matrix")


def roc_curve_chart(fpr: list[float], tpr: list[float], auc: Optional[float] = None):
    fig = go.Figure()
    label = f"ROC (AUC={auc:.3f})" if auc is not None else "ROC"
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=label, line=dict(color=THEME["primary"], width=3))
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(color=THEME["muted"], dash="dash"),
        )
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate")
    return _layout(fig, "ROC Curve")


def prediction_distribution(df: pd.DataFrame):
    if "prediction" not in df.columns:
        return go.Figure()
    counts = df["prediction"].value_counts().reset_index()
    counts.columns = ["prediction", "count"]
    fig = px.pie(
        counts,
        names="prediction",
        values="count",
        color="prediction",
        color_discrete_map={"Normal": THEME["success"], "Anomaly": THEME["danger"]},
        hole=0.45,
    )
    return _layout(fig, "Prediction Distribution")


def dashboard_metric_gauges(accuracy: Optional[float]):
    fig = make_subplots(rows=1, cols=1)
    value = (accuracy or 0) * 100
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%"},
            title={"text": "Model Accuracy"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": THEME["primary"]},
                "steps": [
                    {"range": [0, 60], "color": "#3a1a1a"},
                    {"range": [60, 85], "color": "#3a3310"},
                    {"range": [85, 100], "color": "#123528"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["bg"],
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig
