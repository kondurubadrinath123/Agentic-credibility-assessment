"""
Research Paper Management Module.
Supports adding, managing, running independent experiments for,
and comparing results across multiple research papers.
"""

import json
import uuid
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd
from config import PAPERS_FILE, EXPERIMENTS_FILE


def _load_json(path) -> List[Dict[str, Any]]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def _save_json(path, data: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def list_papers() -> List[Dict[str, Any]]:
    return _load_json(PAPERS_FILE)


def add_paper(
    title: str,
    objectives: str,
    ml_models: List[str],
    dl_models: List[str],
    training_percentages: List[int],
    balancing_methods: List[str],
    preprocessing_config: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    papers = list_papers()
    paper = {
        "paper_id": str(uuid.uuid4())[:8],
        "title": title.strip(),
        "objectives": objectives.strip(),
        "ml_models": ml_models,
        "dl_models": dl_models,
        "training_percentages": training_percentages,
        "balancing_methods": balancing_methods,
        "preprocessing_config": preprocessing_config,
        "notes": notes.strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    papers.append(paper)
    _save_json(PAPERS_FILE, papers)
    return paper


def delete_paper(paper_id: str) -> None:
    papers = [p for p in list_papers() if p["paper_id"] != paper_id]
    _save_json(PAPERS_FILE, papers)


def list_experiments(paper_id: str | None = None) -> List[Dict[str, Any]]:
    exps = _load_json(EXPERIMENTS_FILE)
    if paper_id:
        return [e for e in exps if e.get("paper_id") == paper_id]
    return exps


def save_experiment(result: Dict[str, Any]) -> Dict[str, Any]:
    exps = _load_json(EXPERIMENTS_FILE)
    entry = dict(result)
    entry["experiment_id"] = str(uuid.uuid4())[:8]
    entry["timestamp"] = datetime.now().isoformat(timespec="seconds")
    clean_entry = {
        k: v
        for k, v in entry.items()
        if k not in {"model_object", "y_test", "y_pred", "y_proba", "X_train", "X_test"}
    }
    exps.append(clean_entry)
    _save_json(EXPERIMENTS_FILE, exps)
    return clean_entry


def compare_papers_df() -> pd.DataFrame:
    exps = list_experiments()
    if not exps:
        return pd.DataFrame()
    papers = {p["paper_id"]: p["title"] for p in list_papers()}
    rows = []
    for e in exps:
        rows.append({
            "Paper": papers.get(e.get("paper_id", ""), "Unassigned"),
            "Model": e.get("model_name"),
            "Type": e.get("model_type"),
            "Train %": e.get("train_pct"),
            "Balancing": e.get("balancing_method"),
            "Accuracy": e.get("accuracy"),
            "Precision": e.get("precision"),
            "Recall": e.get("recall"),
            "F1-Score": e.get("f1_score"),
            "ROC-AUC": e.get("roc_auc"),
            "MCC": e.get("mcc"),
            "Train Time (s)": e.get("train_time"),
            "Test Time (s)": e.get("test_time"),
        })
    return pd.DataFrame(rows)
