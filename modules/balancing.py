"""
Class Balancing Module.
Strictly applied ONLY to training data AFTER stratified splitting.
Never applied to test data.
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_class_weight


def get_class_distribution(y) -> Dict[str, int]:
    values, counts = np.unique(np.asarray(y), return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def apply_balancing(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    method: str = "Original (Imbalanced)",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train)
    before_dist = get_class_distribution(y_arr)
    classes = np.unique(y_arr)

    weights_arr = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights_arr)}

    info: Dict[str, Any] = {
        "method": method,
        "before": before_dist,
        "after": before_dist,
        "class_weights": None,
        "note": "",
    }

    if method == "Original (Imbalanced)":
        info["note"] = "No resampling applied; original training distribution preserved."
        return X_arr, y_arr, info

    if method == "Class Weight Adjustment":
        info["class_weights"] = class_weight_dict
        info["note"] = "Loss/objective weighted inversely to class frequencies; row counts unchanged."
        return X_arr, y_arr, info

    if method == "SMOTE":
        min_count = int(min(np.unique(y_arr, return_counts=True)[1]))
        k_neighbors = max(1, min(5, min_count - 1))
        if min_count < 2:
            info["note"] = "Minority class has < 2 samples; SMOTE skipped."
            return X_arr, y_arr, info
        sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        X_res, y_res = sampler.fit_resample(X_arr, y_arr)
        info["after"] = get_class_distribution(y_res)
        info["note"] = f"SMOTE applied with k_neighbors={k_neighbors} on training set only."
        return X_res, y_res, info

    if method == "Random Oversampling":
        sampler = RandomOverSampler(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_arr, y_arr)
        info["after"] = get_class_distribution(y_res)
        info["note"] = "Random oversampling applied to training set only."
        return X_res, y_res, info

    if method == "Random Undersampling":
        sampler = RandomUnderSampler(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_arr, y_arr)
        info["after"] = get_class_distribution(y_res)
        info["note"] = "Random undersampling applied to training set only."
        return X_res, y_res, info

    return X_arr, y_arr, info
