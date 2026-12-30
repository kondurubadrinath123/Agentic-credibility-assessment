"""
Training, Testing & Cross-Validation Engine.
Strictly enforces stratified splitting and post-split class balancing.
"""

import time
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score

from config import DL_MODEL_NAMES
from modules.balancing import apply_balancing
from modules.ml_models import build_ml_model
from modules.dl_models import train_dl_model
from modules.evaluation import compute_metrics


def stratified_split(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    train_pct: int = 80,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    test_size = round(1.0 - (train_pct / 100.0), 4)
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)
    return train_test_split(
        X_arr, y_arr, test_size=test_size, stratify=y_arr, random_state=random_state
    )


def run_experiment(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    train_pct: int = 80,
    balancing_method: str = "Original (Imbalanced)",
    random_state: int = 42,
    paper_id: str | None = None,
    ml_params: Dict[str, Any] | None = None,
    dl_params: Dict[str, Any] | None = None,
    cv_folds: int = 0,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = stratified_split(
        X, y, train_pct=train_pct, random_state=random_state
    )
    X_train_bal, y_train_bal, bal_info = apply_balancing(
        X_train, y_train, method=balancing_method, random_state=random_state
    )

    num_classes = int(len(np.unique(y)))
    is_dl = model_name in DL_MODEL_NAMES
    model_type = "DL" if is_dl else "ML"

    cv_mean_f1 = None
    history = None

    t0 = time.perf_counter()
    if is_dl:
        dp = dl_params or {}
        model, history = train_dl_model(
            model_name=model_name,
            X_train=X_train_bal,
            y_train=y_train_bal,
            num_classes=num_classes,
            epochs=int(dp.get("epochs", 20)),
            batch_size=int(dp.get("batch_size", 32)),
            lr=float(dp.get("lr", 1e-3)),
            optimizer_name=dp.get("optimizer", "Adam"),
            class_weights=bal_info["class_weights"],
            random_state=random_state,
        )
    else:
        model = build_ml_model(
            model_name=model_name,
            class_weights=bal_info["class_weights"],
            random_state=random_state,
            params=ml_params,
        )
        if cv_folds and cv_folds >= 2:
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            scores = cross_val_score(model, X_train_bal, y_train_bal, cv=skf, scoring="f1_weighted")
            cv_mean_f1 = round(float(scores.mean()), 4)
        model.fit(X_train_bal, y_train_bal)
    train_time = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    test_time = round(time.perf_counter() - t1, 4)

    metrics = compute_metrics(y_test, y_pred, y_proba)

    return {
        "paper_id": paper_id,
        "model_name": model_name,
        "model_type": model_type,
        "train_pct": train_pct,
        "test_pct": 100 - train_pct,
        "balancing_method": balancing_method,
        "balancing_info": bal_info,
        "random_state": random_state,
        "train_time": train_time,
        "test_time": test_time,
        "cv_mean_f1": cv_mean_f1,
        "history": history,
        "status": "Completed",
        **metrics,
        "model_object": model,
        "X_train": X_train_bal,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }
