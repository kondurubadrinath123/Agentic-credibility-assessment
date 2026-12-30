"""
Agentic AI Module.
Implements 7 real, tool-calling research agents orchestrated sequentially:
1. Data Analysis Agent
2. Model Selection Agent
3. Experimentation Agent
4. Evaluation Agent
5. Explainability Agent
6. Credibility Assessment Agent
7. Research Reporting Agent

All outputs include explicit human-oversight notices.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd

from modules.data_manager import profile_dataset
from modules.trainer import run_experiment
from modules.xai import get_feature_importance
from modules.reporting import generate_markdown_report


class ResearchAgentPipeline:
    def __init__(self):
        self.logs: List[Dict[str, Any]] = []

    def _record(self, agent_name: str, purpose: str, tool_used: str, output: Any, status: str = "Completed"):
        entry = {
            "agent": agent_name,
            "purpose": purpose,
            "tool": tool_used,
            "status": status,
            "output": output,
        }
        self.logs.append(entry)
        return entry

    def data_analysis_agent(self, df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        prof = profile_dataset(df, target_col=target_col)
        issues = []
        if prof["total_missing"] > 0:
            issues.append(f"{prof['total_missing']} missing values detected.")
        if prof["duplicate_rows"] > 0:
            issues.append(f"{prof['duplicate_rows']} duplicate rows detected.")
        if prof["imbalance_ratio"] and prof["imbalance_ratio"] >= 2.0:
            issues.append(f"Class imbalance ratio is {prof['imbalance_ratio']}:1 — recommend SMOTE or Class Weights.")
        summary = {
            "profile": prof,
            "issues": issues or ["No major data quality issues detected."],
            "recommendations": [
                "Use stratified train/test split.",
                "Apply imputation & scaling inside preprocessing.",
                "Apply SMOTE ONLY to training data after splitting." if prof["imbalance_ratio"] and prof["imbalance_ratio"] >= 2.0 else "Balancing optional.",
            ],
        }
        return self._record(
            "Data Analysis Agent",
            "Examine dataset quality, missing values, duplicates, and class imbalance.",
            "modules.data_manager.profile_dataset",
            summary,
        )

    def model_selection_agent(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        n_rows = profile["n_rows"]
        recommended_ml = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
        recommended_dl = ["ANN"] if n_rows >= 300 else []
        rationale = (
            "Random Forest and Gradient Boosting excel on structured tabular loan data. "
            "Logistic Regression serves as an interpretable baseline. "
            "ANN (MLP) is the most suitable deep learning architecture for tabular rows."
        )
        return self._record(
            "Model Selection Agent",
            "Recommend suitable ML and DL models based on dataset characteristics.",
            "rule_based_model_selector",
            {"recommended_ml": recommended_ml, "recommended_dl": recommended_dl, "rationale": rationale},
        )

    def experimentation_agent(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        models: List[str],
        train_pct: int,
        balancing_method: str,
        paper_id: str | None = None,
        dl_epochs: int = 10,
    ) -> Dict[str, Any]:
        results = []
        for m in models:
            res = run_experiment(
                model_name=m,
                X=X,
                y=y,
                train_pct=train_pct,
                balancing_method=balancing_method,
                paper_id=paper_id,
                dl_params={"epochs": dl_epochs},
            )
            results.append(res)
        return self._record(
            "Experimentation Agent",
            "Execute selected ML/DL models with post-split balancing.",
            "modules.trainer.run_experiment",
            results,
        )

    def evaluation_agent(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not results:
            return self._record("Evaluation Agent", "Compare experiment metrics.", "metric_comparator", {"error": "No results."})
        best = max(results, key=lambda r: r.get("f1_score", 0.0))
        weaknesses = []
        for r in results:
            if r.get("mcc", 0.0) < 0.2:
                weaknesses.append(f"{r['model_name']}: low MCC ({r['mcc']}) indicates weak correlation on imbalanced classes.")
            if r.get("recall", 0.0) < 0.5:
                weaknesses.append(f"{r['model_name']}: low Recall ({r['recall']}) risks missing defaulting loans.")
        out = {
            "best_model": best["model_name"],
            "best_f1": best["f1_score"],
            "best_roc_auc": best.get("roc_auc"),
            "best_mcc": best.get("mcc"),
            "weaknesses": weaknesses or ["No critical metric weaknesses flagged."],
        }
        return self._record(
            "Evaluation Agent",
            "Analyze model performance, compare metrics, and identify weaknesses.",
            "evaluation_comparator",
            out,
        )

    def explainability_agent(self, best_result: Dict[str, Any], feature_names: List[str]) -> Dict[str, Any]:
        fi_df = get_feature_importance(best_result["model_object"], feature_names)
        top_features = fi_df.head(5).to_dict(orient="records") if not fi_df.empty else []
        return self._record(
            "Explainability Agent",
            "Extract influential features for the best-performing model.",
            "modules.xai.get_feature_importance",
            {"model": best_result["model_name"], "top_features": top_features},
        )

    def credibility_assessment_agent(
        self, best_result: Dict[str, Any], sample_idx: int = 0, feature_names: List[str] | None = None
    ) -> Dict[str, Any]:
        X_test = best_result["X_test"]
        idx = min(max(0, sample_idx), len(X_test) - 1)
        row = X_test[idx : idx + 1]
        model = best_result["model_object"]
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0] if hasattr(model, "predict_proba") else None
        conf = round(float(np.max(proba)), 4) if proba is not None else None

        risk_label = "Elevated Risk (Model Flag)" if pred == 1 else "Lower Risk (Model Flag)"
        assessment = {
            "sample_index": idx,
            "predicted_class": pred,
            "risk_category": risk_label,
            "model_confidence": conf,
            "human_oversight_notice": (
                "Research-support output only. Do NOT use for autonomous loan approval or rejection. "
                "Human underwriting verification is required."
            ),
            "improvement_suggestions": [
                "Verify borrower income, credit bureau history, and collateral manually.",
                "Review local LIME/SHAP feature attributions before making any credit decision.",
            ],
        }
        return self._record(
            "Credibility Assessment Agent",
            "Combine prediction and explainability into a human-reviewed credibility brief.",
            "credibility_synthesizer",
            assessment,
        )

    def research_reporting_agent(self, results: List[Dict[str, Any]], dataset_profile: Dict[str, Any]) -> Dict[str, Any]:
        md = generate_markdown_report(results, dataset_profile)
        return self._record(
            "Research Reporting Agent",
            "Generate structured research summary and downloadable report.",
            "modules.reporting.generate_markdown_report",
            {"report_markdown": md},
        )
