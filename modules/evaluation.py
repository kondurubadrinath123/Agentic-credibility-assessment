"""
Model Evaluation & Visualization Module.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from config import MODEL_COLOR_MAP


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique_classes = np.unique(y_true)
    avg = "binary" if len(unique_classes) == 2 else "weighted"

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    auc = None
    if y_proba is not None:
        try:
            if len(unique_classes) == 2:
                auc = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
        except ValueError:
            auc = None

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "mcc": round(mcc, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def plot_confusion_matrix(cm: List[List[int]], labels: List[str] | None = None, title: str = "Confusion Matrix"):
    cm_arr = np.asarray(cm)
    tick_labels = labels or [f"Class {i}" for i in range(cm_arr.shape[0])]
    fig = px.imshow(
        cm_arr,
        text_auto=True,
        x=tick_labels,
        y=tick_labels,
        color_continuous_scale="Blues",
        labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
        title=title,
    )
    fig.update_layout(margin=dict(l=40, r=20, t=50, b=40))
    return fig


def plot_model_comparison(results: List[Dict[str, Any]], metric: str = "f1_score"):
    df = pd.DataFrame([
        {
            "Model": r["model_name"],
            "Value": r.get(metric) if r.get(metric) is not None else 0.0,
            "Type": r["model_type"],
        }
        for r in results
    ])
    colors = [MODEL_COLOR_MAP.get(m, "#4c78a8") for m in df["Model"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Model"],
                y=df["Value"],
                marker_color=colors,
                text=[f"{v:.3f}" for v in df["Value"]],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=f"Model Comparison — {metric.replace('_', ' ').title()}",
        yaxis=dict(range=[0, 1.05], title=metric.replace("_", " ").title()),
        xaxis_title="Model",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_roc_curves(results: List[Dict[str, Any]]):
    fig = go.Figure()
    for r in results:
        y_test = r.get("y_test")
        y_proba = r.get("y_proba")
        if y_test is None or y_proba is None or y_proba.shape[1] != 2:
            continue
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        auc_val = r.get("roc_auc")
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{r['model_name']} (AUC={auc_val:.3f})" if auc_val is not None else r["model_name"],
                line=dict(color=MODEL_COLOR_MAP.get(r["model_name"], "#333333"), width=2),
            )
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray"))
    )
    fig.update_layout(
        title="ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_dl_history(history: Dict[str, List[float]], model_name: str):
    epochs = list(range(1, len(history["loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers", name="Loss"))
    fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"], mode="lines+markers", name="Accuracy"))
    fig.update_layout(
        title=f"{model_name} — Training Loss & Accuracy Curves",
        xaxis_title="Epoch",
        yaxis_title="Value",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
