"""
Explainable AI (XAI) Module.
Provides global feature importance, SHAP explanations, and LIME local explanations.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd


def get_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.mean(np.abs(np.asarray(model.coef_, dtype=float)), axis=0)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    df = pd.DataFrame({"Feature": feature_names, "Importance": vals})
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)


def compute_shap_summary(model, X_sample: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    import shap

    X_arr = np.asarray(X_sample, dtype=np.float32)
    X_bg = X_arr[: min(50, len(X_arr))]
    X_eval = X_arr[: min(100, len(X_arr))]

    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_eval)
    except Exception:
        predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        explainer = shap.KernelExplainer(predict_fn, X_bg)
        shap_vals = explainer.shap_values(X_eval[: min(15, len(X_eval))])

    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[-1])
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        sv = shap_vals[:, :, -1]
    else:
        sv = np.asarray(shap_vals)

    mean_abs = np.mean(np.abs(sv), axis=0)
    df = pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": mean_abs})
    df = df.sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)
    return {"global_df": df, "shap_values": sv}


def compute_lime_explanation(
    model,
    X_train: np.ndarray,
    instance: np.ndarray,
    feature_names: List[str],
    class_names: List[str] | None = None,
    num_features: int = 8,
) -> pd.DataFrame:
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_train, dtype=np.float32),
        feature_names=feature_names,
        class_names=class_names or ["Class 0", "Class 1"],
        mode="classification",
    )
    predict_fn = model.predict_proba
    exp = explainer.explain_instance(
        np.asarray(instance, dtype=np.float32),
        predict_fn,
        num_features=min(num_features, len(feature_names)),
    )
    rows = [{"Feature Condition": k, "Contribution": round(float(v), 4)} for k, v in exp.as_list()]
    return pd.DataFrame(rows)
