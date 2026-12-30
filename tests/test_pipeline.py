"""Automated smoke tests for the research pipeline."""

from modules.data_manager import generate_sample_dataset, preprocess_dataset
from modules.trainer import run_experiment


def test_ml_and_dl_pipeline():
    df = generate_sample_dataset(150, random_state=42)
    X, y, meta = preprocess_dataset(df, target_col="Risk_Flag")
    res_ml = run_experiment("Random Forest", X, y, train_pct=80, balancing_method="SMOTE")
    res_dl = run_experiment("ANN", X, y, train_pct=80, balancing_method="SMOTE", dl_params={"epochs": 2})
    assert 0.0 <= res_ml["accuracy"] <= 1.0
    assert 0.0 <= res_dl["accuracy"] <= 1.0
    assert len(res_dl["history"]["loss"]) == 2
