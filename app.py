"""
From Predictive ML to Agentic Credibility Assessment
Complete 13-Section Streamlit Research Dashboard (ML, PyTorch DL, XAI, Agentic AI).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from config import (
    NAV_SECTIONS,
    ML_MODEL_NAMES,
    DL_MODEL_NAMES,
    TRAINING_PERCENTAGES,
    BALANCING_METHODS,
    DL_ARCHITECTURAL_NOTES,
)
from modules.data_manager import (
    load_csv,
    generate_sample_dataset,
    profile_dataset,
    preprocess_dataset,
)
from modules.balancing import apply_balancing
from modules.paper_manager import (
    list_papers,
    add_paper,
    delete_paper,
    save_experiment,
    compare_papers_df,
)
from modules.trainer import run_experiment, stratified_split
from modules.evaluation import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curves,
    plot_dl_history,
)
from modules.xai import get_feature_importance, compute_shap_summary, compute_lime_explanation
from modules.agents import ResearchAgentPipeline
from modules.reporting import results_to_dataframe, generate_markdown_report

st.set_page_config(
    page_title="From Predictive ML to Agentic Credibility Assessment",
    page_icon="⚖️",
    layout="wide",
)

import csv
from datetime import datetime
from pathlib import Path

VISITORS_LOG = Path("data/visitors.csv")
VISITORS_LOG.parent.mkdir(parents=True, exist_ok=True)


def log_visitor(name: str):
    file_exists = VISITORS_LOG.exists()
    with open(VISITORS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Timestamp"])
        writer.writerow([name.strip(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")])


if "visitor_name" not in st.session_state:
    st.session_state.visitor_name = None

if not st.session_state.visitor_name:
    st.title("Welcome to Agentic Credibility Assessment")
    with st.form("visitor_form"):
        name_input = st.text_input("Enter your name to continue:")
        submitted = st.form_submit_button("Enter App")
        if submitted:
            if name_input.strip():
                st.session_state.visitor_name = name_input.strip()
                log_visitor(name_input)
                st.rerun()
            else:
                st.warning("Please enter your name.")
    st.stop()

try:
    with open("assets/styles.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except OSError:
    pass

# Initialize session state
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "target_col" not in st.session_state:
    st.session_state.target_col = None
if "X_proc" not in st.session_state:
    st.session_state.X_proc = None
if "y_proc" not in st.session_state:
    st.session_state.y_proc = None
if "proc_meta" not in st.session_state:
    st.session_state.proc_meta = None
if "results" not in st.session_state:
    st.session_state.results = []
if "agent_logs" not in st.session_state:
    st.session_state.agent_logs = []

# Sidebar Navigation
st.sidebar.title("⚖️ Agentic Credibility")
st.sidebar.caption("ML • PyTorch DL • XAI • Agentic AI")
section = st.sidebar.radio("Navigation", NAV_SECTIONS)
st.sidebar.markdown("---")
st.sidebar.info("Research-support tool only. Human oversight is required for all credit decisions.")

st.title("From Predictive ML to Agentic Credibility Assessment")
st.caption("Academic research platform for loan-risk prediction, class balancing, explainability, and agent-based assessment.")

# 1. Dashboard Overview
if section == "Dashboard Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Loaded", "Yes" if st.session_state.raw_df is not None else "No")
    c2.metric("Research Papers", len(list_papers()))
    c3.metric("Session Experiments", len(st.session_state.results))
    c4.metric("Available Models", f"{len(ML_MODEL_NAMES)} ML / {len(DL_MODEL_NAMES)} DL")

    if st.session_state.results:
        best = max(st.session_state.results, key=lambda r: r.get("f1_score", 0.0))
        st.success(f"Best model so far: **{best['model_name']}** ({best['model_type']}) — F1: {best['f1_score']}, ROC-AUC: {best.get('roc_auc')}, MCC: {best['mcc']}")
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_model_comparison(st.session_state.results, "accuracy"), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_model_comparison(st.session_state.results, "f1_score"), use_container_width=True)
    else:
        st.info("Upload a CSV in **Dataset Management** (or load the demo dataset), preprocess it, and run ML/DL experiments.")

# 2. Dataset Management
elif section == "Dataset Management":
    st.header("Dataset Management")
    uploaded = st.file_uploader("Upload Loan / Financial CSV Dataset", type=["csv"])
    if uploaded is not None:
        st.session_state.raw_df = load_csv(uploaded)
        st.success(f"Loaded uploaded CSV: {st.session_state.raw_df.shape[0]} rows × {st.session_state.raw_df.shape[1]} columns.")
    if st.button("Load Synthetic Banking Dataset (Demo)"):
        st.session_state.raw_df = generate_sample_dataset(1000)
        st.session_state.target_col = "Risk_Flag"
        st.success("Loaded synthetic banking dataset (1,000 rows, 10 columns).")

    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
        cols = df.columns.tolist()
        default_idx = cols.index(st.session_state.target_col) if st.session_state.target_col in cols else len(cols) - 1
        target = st.selectbox("Select Target Column", cols, index=default_idx)
        st.session_state.target_col = target
        prof = profile_dataset(df, target_col=target)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", prof["n_rows"])
        m2.metric("Columns", prof["n_cols"])
        m3.metric("Missing Values", prof["total_missing"])
        m4.metric("Duplicate Rows", prof["duplicate_rows"])

        st.write("**Numerical Columns:**", prof["numerical_cols"])
        st.write("**Categorical Columns:**", prof["categorical_cols"])
        if prof["class_distribution"]:
            cd_df = pd.DataFrame(list(prof["class_distribution"].items()), columns=["Class", "Count"])
            st.plotly_chart(px.bar(cd_df, x="Class", y="Count", title="Target Class Distribution"), use_container_width=True)

# 3. Research Paper Management
elif section == "Research Paper Management":
    st.header("Research Paper Management")
    with st.form("add_paper_form"):
        p_title = st.text_input("Paper Title", value="Loan Default Prediction Study")
        p_obj = st.text_area("Research Objectives", value="Compare ML & PyTorch DL models with SMOTE balancing.")
        p_ml = st.multiselect("ML Models", ML_MODEL_NAMES, default=["Logistic Regression", "Random Forest"])
        p_dl = st.multiselect("DL Models", DL_MODEL_NAMES, default=["ANN"])
        p_splits = st.multiselect("Training Percentages (%)", TRAINING_PERCENTAGES, default=[80])
        p_bal = st.multiselect("Balancing Methods", BALANCING_METHODS, default=["Original (Imbalanced)", "SMOTE"])
        if st.form_submit_button("Save Research Paper"):
            p = add_paper(p_title, p_obj, p_ml, p_dl, p_splits, p_bal, {"scaling": "standard"})
            st.success(f"Saved paper: {p['title']} (ID: {p['paper_id']})")

    papers = list_papers()
    if papers:
        st.subheader("Registered Research Papers")
        for p in papers:
            with st.expander(f"{p['title']} (ID: {p['paper_id']})"):
                st.write("**Objectives:**", p["objectives"])
                st.write("**ML:**", p["ml_models"], "| **DL:**", p["dl_models"])
                st.write("**Splits:**", p["training_percentages"], "| **Balancing:**", p["balancing_methods"])
                if st.button(f"Delete {p['paper_id']}", key=f"del_{p['paper_id']}"):
                    delete_paper(p["paper_id"])
                    st.rerun()
    comp = compare_papers_df()
    if not comp.empty:
        st.subheader("Cross-Paper Experiment Comparison")
        st.dataframe(comp, use_container_width=True)

# 4. Data Preprocessing
elif section == "Data Preprocessing":
    st.header("Data Preprocessing")
    if st.session_state.raw_df is None or not st.session_state.target_col:
        st.warning("Load a dataset and select a target column in **Dataset Management** first.")
    else:
        df = st.session_state.raw_df
        target = st.session_state.target_col
        drop_cols = st.multiselect("Columns to drop (e.g., IDs)", [c for c in df.columns if c != target])
        drop_dups = st.checkbox("Drop duplicate rows", value=True)
        num_imp = st.selectbox("Numerical Imputation", ["median", "mean", "most_frequent"])
        cat_imp = st.selectbox("Categorical Imputation", ["most_frequent", "constant"])
        enc = st.selectbox("Categorical Encoding", ["onehot", "label"])
        scl = st.selectbox("Feature Scaling", ["standard", "minmax", "robust", "none"])

        if st.button("Apply Preprocessing"):
            X_p, y_p, meta = preprocess_dataset(
                df,
                target_col=target,
                drop_cols=drop_cols,
                drop_duplicates=drop_dups,
                num_impute_strategy=num_imp,
                cat_impute_strategy=cat_imp,
                encoding_method=enc,
                scaling_method=scl,
            )
            st.session_state.X_proc = X_p
            st.session_state.y_proc = y_p
            st.session_state.proc_meta = meta
            st.success(f"Processed dataset: {meta['n_rows_after']} rows × {meta['n_features_after']} features.")

        if st.session_state.X_proc is not None:
            st.subheader("Processed Feature Preview")
            st.dataframe(st.session_state.X_proc.head(15), use_container_width=True)

# 5. Machine Learning Experiments
elif section == "Machine Learning Experiments":
    st.header("Machine Learning Experiments (8 Scikit-learn Models)")
    if st.session_state.X_proc is None:
        st.warning("Run **Data Preprocessing** first.")
    else:
        selected_ml = st.multiselect("Select ML Models", ML_MODEL_NAMES, default=["Logistic Regression", "Random Forest"])
        train_pct = st.selectbox("Training Percentage (%)", TRAINING_PERCENTAGES, index=TRAINING_PERCENTAGES.index(80))
        balancing = st.selectbox("Class Balancing (Applied to Train Set ONLY)", BALANCING_METHODS, index=1)
        rand_state = st.number_input("Random State", value=42, step=1)
        cv_folds = st.selectbox("Cross-Validation Folds (0 = disabled)", [0, 3, 5], index=0)

        if st.button("Run Selected ML Models"):
            prog = st.progress(0)
            for idx, m in enumerate(selected_ml):
                with st.spinner(f"Training {m}..."):
                    res = run_experiment(
                        model_name=m,
                        X=st.session_state.X_proc,
                        y=st.session_state.y_proc,
                        train_pct=train_pct,
                        balancing_method=balancing,
                        random_state=int(rand_state),
                        cv_folds=int(cv_folds),
                    )
                    st.session_state.results.append(res)
                    save_experiment(res)
                prog.progress((idx + 1) / len(selected_ml))
            st.success("Completed ML experiments!")

        ml_res = [r for r in st.session_state.results if r["model_type"] == "ML"]
        if ml_res:
            st.dataframe(results_to_dataframe(ml_res), use_container_width=True)

# 6. Deep Learning Experiments
elif section == "Deep Learning Experiments":
    st.header("Deep Learning Experiments (6 PyTorch Architectures)")
    if st.session_state.X_proc is None:
        st.warning("Run **Data Preprocessing** first.")
    else:
        selected_dl = st.multiselect("Select PyTorch DL Models", DL_MODEL_NAMES, default=["ANN"])
        for m in selected_dl:
            st.caption(f"**{m}:** {DL_ARCHITECTURAL_NOTES[m]}")

        c1, c2, c3, c4 = st.columns(4)
        epochs = c1.number_input("Epochs", min_value=1, max_value=200, value=15)
        batch_size = c2.selectbox("Batch Size", [16, 32, 64, 128], index=1)
        lr = c3.number_input("Learning Rate", value=0.001, format="%.5f")
        opt = c4.selectbox("Optimizer", ["Adam", "SGD", "RMSprop"])

        train_pct = st.selectbox("Training Percentage (%)", TRAINING_PERCENTAGES, index=TRAINING_PERCENTAGES.index(80), key="dl_tp")
        balancing = st.selectbox("Class Balancing (Train Set ONLY)", BALANCING_METHODS, index=1, key="dl_bal")

        if st.button("Train Selected PyTorch DL Models"):
            prog = st.progress(0)
            for idx, m in enumerate(selected_dl):
                with st.spinner(f"Training PyTorch {m}..."):
                    res = run_experiment(
                        model_name=m,
                        X=st.session_state.X_proc,
                        y=st.session_state.y_proc,
                        train_pct=train_pct,
                        balancing_method=balancing,
                        dl_params={"epochs": int(epochs), "batch_size": int(batch_size), "lr": float(lr), "optimizer": opt},
                    )
                    st.session_state.results.append(res)
                    save_experiment(res)
                prog.progress((idx + 1) / len(selected_dl))
            st.success("Completed PyTorch DL experiments!")

        dl_res = [r for r in st.session_state.results if r["model_type"] == "DL"]
        if dl_res:
            st.dataframe(results_to_dataframe(dl_res), use_container_width=True)
            if selected_dl:
                for r in dl_res[-len(selected_dl):]:
                    if r.get("history"):
                        st.plotly_chart(plot_dl_history(r["history"], r["model_name"]), use_container_width=True)

# 7. Training and Testing
elif section == "Training and Testing":
    st.header("Training and Testing Split Explorer")
    if st.session_state.X_proc is None:
        st.warning("Run **Data Preprocessing** first.")
    else:
        tp = st.selectbox("Training Percentage (%)", TRAINING_PERCENTAGES, index=TRAINING_PERCENTAGES.index(80), key="tt_tp")
        rs = st.number_input("Random State", value=42, step=1, key="tt_rs")
        X_tr, X_te, y_tr, y_te = stratified_split(st.session_state.X_proc, st.session_state.y_proc, train_pct=tp, random_state=int(rs))
        c1, c2 = st.columns(2)
        c1.metric("Training Rows", f"{len(X_tr)} ({tp}%)")
        c2.metric("Testing Rows", f"{len(X_te)} ({100 - tp}%)")
        st.write("**Note:** Class balancing is strictly applied to the training split only; the testing split remains untouched.")

# 8. Class Balancing
elif section == "Class Balancing":
    st.header("Class Balancing (Post-Split Training Data)")
    if st.session_state.X_proc is None:
        st.warning("Run **Data Preprocessing** first.")
    else:
        method = st.selectbox("Balancing Strategy", BALANCING_METHODS, index=1, key="cb_m")
        X_tr, X_te, y_tr, y_te = stratified_split(st.session_state.X_proc, st.session_state.y_proc, train_pct=80)
        _, _, info = apply_balancing(X_tr, y_tr, method=method)
        st.info(info["note"])
        c1, c2 = st.columns(2)
        b_df = pd.DataFrame(list(info["before"].items()), columns=["Class", "Count"])
        a_df = pd.DataFrame(list(info["after"].items()), columns=["Class", "Count"])
        c1.plotly_chart(px.bar(b_df, x="Class", y="Count", title="Before Balancing (Train)"), use_container_width=True)
        c2.plotly_chart(px.bar(a_df, x="Class", y="Count", title="After Balancing (Train)"), use_container_width=True)

# 9. Model Comparison
elif section == "Model Comparison":
    st.header("Model Comparison & Diagnostics")
    if not st.session_state.results:
        st.warning("No experiments completed yet. Run ML or DL experiments first.")
    else:
        df_res = results_to_dataframe(st.session_state.results)
        st.dataframe(df_res, use_container_width=True)
        metric = st.selectbox("Ranking Metric", ["f1_score", "accuracy", "precision", "recall", "roc_auc", "mcc"])
        st.plotly_chart(plot_model_comparison(st.session_state.results, metric), use_container_width=True)
        st.plotly_chart(plot_roc_curves(st.session_state.results), use_container_width=True)

        chosen_idx = st.selectbox(
            "Inspect Confusion Matrix for Experiment",
            list(range(len(st.session_state.results))),
            format_func=lambda i: f"{st.session_state.results[i]['model_name']} ({st.session_state.results[i]['balancing_method']})",
        )
        chosen = st.session_state.results[chosen_idx]
        st.plotly_chart(
            plot_confusion_matrix(chosen["confusion_matrix"], title=f"Confusion Matrix — {chosen['model_name']}"),
            use_container_width=True,
        )

# 10. Explainable AI
elif section == "Explainable AI":
    st.header("Explainable AI (SHAP, LIME & Feature Importance)")
    if not st.session_state.results:
        st.warning("Run at least one experiment first.")
    else:
        idx = st.selectbox(
            "Select Model to Explain",
            list(range(len(st.session_state.results))),
            format_func=lambda i: f"{st.session_state.results[i]['model_name']} ({st.session_state.results[i]['model_type']})",
        )
        res = st.session_state.results[idx]
        fnames = st.session_state.proc_meta["feature_names"]
        fi = get_feature_importance(res["model_object"], fnames)
        if not fi.empty:
            st.subheader("Global Feature Importance")
            st.plotly_chart(px.bar(fi.head(15), x="Importance", y="Feature", orientation="h", title="Top Features"), use_container_width=True)
        else:
            st.info("This model type does not expose built-in `feature_importances_` or `coef_`. Use SHAP or LIME below.")

        if st.button("Compute SHAP Summary"):
            with st.spinner("Computing SHAP values..."):
                try:
                    out = compute_shap_summary(res["model_object"], res["X_test"], fnames)
                    st.plotly_chart(px.bar(out["global_df"].head(15), x="Mean |SHAP|", y="Feature", orientation="h", title="SHAP Global Summary"), use_container_width=True)
                except Exception as e:
                    st.error(f"SHAP computation error: {e}")

        row_idx = st.number_input("Test Instance Index for LIME", min_value=0, max_value=max(0, len(res["X_test"]) - 1), value=0)
        if st.button("Compute LIME Local Explanation"):
            with st.spinner("Computing LIME explanation..."):
                try:
                    lime_df = compute_lime_explanation(
                        res["model_object"],
                        res["X_train"],
                        res["X_test"][int(row_idx)],
                        fnames,
                        class_names=st.session_state.proc_meta["class_labels"],
                    )
                    st.dataframe(lime_df, use_container_width=True)
                except Exception as e:
                    st.error(f"LIME computation error: {e}")

# 11. Agentic AI
elif section == "Agentic AI":
    st.header("Agentic AI Workflow (7 Tool-Calling Agents)")
    st.markdown('<div class="oversight-banner">Human-in-the-loop research workflow: Data Analysis → Model Selection → Experimentation → Evaluation → Explainability → Credibility Assessment → Research Report</div>', unsafe_allow_html=True)
    if st.session_state.X_proc is None:
        st.warning("Load and preprocess a dataset first.")
    else:
        if st.button("Execute Full 7-Agent Research Pipeline"):
            pipe = ResearchAgentPipeline()
            with st.spinner("Running 7 sequential agents..."):
                a1 = pipe.data_analysis_agent(st.session_state.raw_df, st.session_state.target_col)
                a2 = pipe.model_selection_agent(a1["output"]["profile"])
                chosen_models = a2["output"]["recommended_ml"] + a2["output"]["recommended_dl"]
                a3 = pipe.experimentation_agent(st.session_state.X_proc, st.session_state.y_proc, chosen_models, train_pct=80, balancing_method="SMOTE", dl_epochs=10)
                st.session_state.results.extend(a3["output"])
                a4 = pipe.evaluation_agent(a3["output"])
                best_res = max(a3["output"], key=lambda r: r.get("f1_score", 0.0))
                a5 = pipe.explainability_agent(best_res, st.session_state.proc_meta["feature_names"])
                a6 = pipe.credibility_assessment_agent(best_res, sample_idx=0, feature_names=st.session_state.proc_meta["feature_names"])
                a7 = pipe.research_reporting_agent(a3["output"], a1["output"]["profile"])
                st.session_state.agent_logs = pipe.logs
            st.success("All 7 agents completed execution using real data and models.")

        for log in st.session_state.agent_logs:
            with st.expander(f"✅ {log['agent']} — {log['status']} (Tool: {log['tool']})"):
                st.write("**Purpose:**", log["purpose"])
                if isinstance(log["output"], list):
                    st.dataframe(results_to_dataframe(log["output"]), use_container_width=True)
                elif isinstance(log["output"], dict) and "report_markdown" in log["output"]:
                    st.markdown(log["output"]["report_markdown"])
                else:
                    st.json(log["output"])

# 12. Credibility Assessment
elif section == "Credibility Assessment":
    st.header("Credibility Assessment (With Human Oversight)")
    st.markdown('<div class="oversight-banner">This is a research-support assessment, NOT an automated loan approval or rejection decision.</div>', unsafe_allow_html=True)
    if not st.session_state.results:
        st.warning("Run at least one model experiment first.")
    else:
        best = max(st.session_state.results, key=lambda r: r.get("f1_score", 0.0))
        row_idx = st.number_input("Select Test Applicant Index", min_value=0, max_value=max(0, len(best["X_test"]) - 1), value=0, key="ca_idx")
        pipe = ResearchAgentPipeline()
        ca = pipe.credibility_assessment_agent(best, sample_idx=int(row_idx), feature_names=st.session_state.proc_meta["feature_names"])
        out = ca["output"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model Used", best["model_name"])
        c2.metric("Risk Category", out["risk_category"])
        c3.metric("Model Confidence", out["model_confidence"])
        st.warning(out["human_oversight_notice"])
        st.write("**Suggested Human Verification Steps:**")
        for s in out["improvement_suggestions"]:
            st.write(f"- {s}")

# 13. Research Reports
elif section == "Research Reports":
    st.header("Research Reports & Export")
    if not st.session_state.results:
        st.warning("Run experiments to generate downloadable reports.")
    else:
        df_res = results_to_dataframe(st.session_state.results)
        prof = profile_dataset(st.session_state.raw_df, st.session_state.target_col) if st.session_state.raw_df is not None else None
        md = generate_markdown_report(st.session_state.results, prof)
        st.download_button("Download Experiment Results (CSV)", df_res.to_csv(index=False).encode("utf-8"), file_name="experiment_results.csv", mime="text/csv")
        st.download_button("Download Research Report (Markdown)", md.encode("utf-8"), file_name="research_report.md", mime="text/markdown")
        st.markdown("---")
        st.markdown(md)
