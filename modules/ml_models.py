"""
Machine Learning Models Module.
Implements 8 selectable Scikit-learn classification algorithms with optional
class-weight adjustment and configurable hyperparameters.
"""

from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def build_ml_model(
    model_name: str,
    class_weights: Dict[int, float] | None = None,
    random_state: int = 42,
    params: Dict[str, Any] | None = None,
):
    p = params or {}
    cw = class_weights if class_weights is not None else None

    if model_name == "Logistic Regression":
        return LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=int(p.get("max_iter", 1000)),
            class_weight=cw,
            random_state=random_state,
        )
    if model_name == "Gaussian Naive Bayes":
        return GaussianNB(var_smoothing=float(p.get("var_smoothing", 1e-9)))
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=p.get("max_depth", None),
            min_samples_split=int(p.get("min_samples_split", 2)),
            class_weight=cw,
            random_state=random_state,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=p.get("max_depth", None),
            class_weight=cw,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "K-Nearest Neighbors":
        return KNeighborsClassifier(
            n_neighbors=int(p.get("n_neighbors", 5)),
            weights=p.get("weights", "uniform"),
            n_jobs=-1,
        )
    if model_name == "Support Vector Machine":
        return SVC(
            C=float(p.get("C", 1.0)),
            kernel=p.get("kernel", "rbf"),
            probability=True,
            class_weight=cw,
            random_state=random_state,
        )
    if model_name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            learning_rate=float(p.get("learning_rate", 1.0)),
            random_state=random_state,
        )
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            max_depth=int(p.get("max_depth", 3)),
            random_state=random_state,
        )
    raise ValueError(f"Unsupported ML model: {model_name}")
