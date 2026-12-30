"""
Research Reporting Module.
Generates downloadable CSV and Markdown academic experiment reports.
"""

from typing import Dict, Any, List
import pandas as pd


def results_to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Model": r.get("model_name"),
            "Type": r.get("model_type"),
            "Train %": r.get("train_pct"),
            "Balancing": r.get("balancing_method"),
            "Accuracy": r.get("accuracy"),
            "Precision": r.get("precision"),
            "Recall": r.get("recall"),
            "F1-Score": r.get("f1_score"),
            "ROC-AUC": r.get("roc_auc"),
            "MCC": r.get("mcc"),
            "Train Time (s)": r.get("train_time"),
            "Test Time (s)": r.get("test_time"),
        })
    return pd.DataFrame(rows)


def generate_markdown_report(results: List[Dict[str, Any]], dataset_profile: Dict[str, Any] | None = None) -> str:
    lines = [
        "# Research Report: From Predictive ML to Agentic Credibility Assessment",
        "",
        "> **Oversight Notice:** This report is generated for academic research support only.",
        "",
    ]
    if dataset_profile:
        lines.extend([
            "## 1. Dataset Summary",
            f"- **Rows:** {dataset_profile.get('n_rows')}",
            f"- **Columns:** {dataset_profile.get('n_cols')}",
            f"- **Missing Values:** {dataset_profile.get('total_missing')}",
            f"- **Duplicate Rows:** {dataset_profile.get('duplicate_rows')}",
            f"- **Imbalance Ratio:** {dataset_profile.get('imbalance_ratio')}",
            "",
        ])

    if results:
        df = results_to_dataframe(results)
        best = max(results, key=lambda r: r.get("f1_score", 0.0))
        lines.extend([
            "## 2. Experiment Results",
            df.to_markdown(index=False),
            "",
            "## 3. Best Performing Model",
            f"- **Model:** {best.get('model_name')} ({best.get('model_type')})",
            f"- **F1-Score:** {best.get('f1_score')}",
            f"- **ROC-AUC:** {best.get('roc_auc')}",
            f"- **MCC:** {best.get('mcc')}",
            "",
        ])
    else:
        lines.append("No experiment results recorded yet.")
    return "\n".join(lines)
