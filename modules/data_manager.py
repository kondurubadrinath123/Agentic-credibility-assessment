"""
Dynamic Dataset Management & Preprocessing Module.
Works with any loan or financial CSV dataset without hardcoding column names.
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder


def load_csv(uploaded_file_or_path) -> pd.DataFrame:
    return pd.read_csv(uploaded_file_or_path)


def generate_sample_dataset(n_rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Optional synthetic banking dataset for quick smoke-testing."""
    rng = np.random.default_rng(random_state)
    income = rng.normal(65000, 22000, n_rows).clip(18000, 220000).round(0)
    age = rng.integers(21, 68, n_rows)
    experience = np.clip(age - rng.integers(18, 25, n_rows), 0, 45)
    job_yrs = np.clip(rng.integers(0, 15, n_rows), 0, experience)
    house_yrs = rng.integers(1, 20, n_rows)
    loan_amt = (income * rng.uniform(0.15, 0.9, n_rows)).round(0)
    house_own = rng.choice(["rented", "owned", "neither"], n_rows, p=[0.6, 0.3, 0.1])
    car_own = rng.choice(["yes", "no"], n_rows, p=[0.45, 0.55])
    marital = rng.choice(["single", "married"], n_rows, p=[0.48, 0.52])

    risk_score = (
        -0.00003 * income
        + 0.00004 * loan_amt
        - 0.04 * job_yrs
        + 0.6 * (house_own == "neither").astype(float)
        + 0.3 * (house_own == "rented").astype(float)
        + rng.normal(0, 0.6, n_rows)
    )
    threshold = np.quantile(risk_score, 0.85)
    risk_flag = (risk_score > threshold).astype(int)

    return pd.DataFrame({
        "Income": income,
        "Age": age,
        "Experience": experience,
        "Current_Job_Years": job_yrs,
        "Current_House_Years": house_yrs,
        "Loan_Amount": loan_amt,
        "House_Ownership": house_own,
        "Car_Ownership": car_own,
        "Marital_Status": marital,
        "Risk_Flag": risk_flag,
    })


def identify_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return {"numerical": num_cols, "categorical": cat_cols}


def profile_dataset(df: pd.DataFrame, target_col: str | None = None) -> Dict[str, Any]:
    col_types = identify_column_types(df)
    missing_counts = df.isnull().sum()
    missing_dict = {str(k): int(v) for k, v in missing_counts[missing_counts > 0].items()}
    duplicate_count = int(df.duplicated().sum())

    profile: Dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numerical_cols": col_types["numerical"],
        "categorical_cols": col_types["categorical"],
        "missing_values": missing_dict,
        "total_missing": int(missing_counts.sum()),
        "duplicate_rows": duplicate_count,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 3),
        "class_distribution": {},
        "imbalance_ratio": None,
    }

    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False)
        profile["class_distribution"] = {str(k): int(v) for k, v in vc.items()}
        if len(vc) >= 2 and vc.min() > 0:
            profile["imbalance_ratio"] = round(float(vc.max() / vc.min()), 2)

    return profile


def preprocess_dataset(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: List[str] | None = None,
    drop_duplicates: bool = True,
    num_impute_strategy: str = "median",
    cat_impute_strategy: str = "most_frequent",
    encoding_method: str = "onehot",
    scaling_method: str = "standard",
    max_onehot_cardinality: int = 20,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    work_df = df.copy()
    if drop_duplicates:
        work_df = work_df.drop_duplicates().reset_index(drop=True)

    work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)

    cols_to_remove = [c for c in (drop_cols or []) if c in work_df.columns and c != target_col]
    if cols_to_remove:
        work_df = work_df.drop(columns=cols_to_remove)

    y_raw = work_df[target_col]
    X_raw = work_df.drop(columns=[target_col])

    target_encoder = LabelEncoder()
    y_encoded = pd.Series(target_encoder.fit_transform(y_raw.astype(str)), name=target_col)
    class_labels = [str(c) for c in target_encoder.classes_]

    col_types = identify_column_types(X_raw)
    num_cols = col_types["numerical"]
    cat_cols = col_types["categorical"]

    processed_parts = []
    if num_cols:
        num_imputer = SimpleImputer(strategy=num_impute_strategy)
        X_num = pd.DataFrame(
            num_imputer.fit_transform(X_raw[num_cols]),
            columns=num_cols,
            index=X_raw.index,
        )
        if scaling_method == "standard":
            scaler = StandardScaler()
            X_num = pd.DataFrame(scaler.fit_transform(X_num), columns=num_cols, index=X_raw.index)
        elif scaling_method == "minmax":
            scaler = MinMaxScaler()
            X_num = pd.DataFrame(scaler.fit_transform(X_num), columns=num_cols, index=X_raw.index)
        elif scaling_method == "robust":
            scaler = RobustScaler()
            X_num = pd.DataFrame(scaler.fit_transform(X_num), columns=num_cols, index=X_raw.index)
        processed_parts.append(X_num)

    encoded_info = {}
    if cat_cols:
        cat_imputer = SimpleImputer(strategy=cat_impute_strategy)
        X_cat = pd.DataFrame(
            cat_imputer.fit_transform(X_raw[cat_cols].astype(str)),
            columns=cat_cols,
            index=X_raw.index,
        )
        if encoding_method == "onehot":
            low_card = [c for c in cat_cols if X_cat[c].nunique() <= max_onehot_cardinality]
            high_card = [c for c in cat_cols if X_cat[c].nunique() > max_onehot_cardinality]
            if low_card:
                dummies = pd.get_dummies(X_cat[low_card], drop_first=False, dtype=float)
                processed_parts.append(dummies)
                encoded_info["onehot_cols"] = low_card
            if high_card:
                for c in high_card:
                    le = LabelEncoder()
                    X_cat[c] = le.fit_transform(X_cat[c].astype(str)).astype(float)
                processed_parts.append(X_cat[high_card])
                encoded_info["label_encoded_high_card"] = high_card
        else:
            for c in cat_cols:
                le = LabelEncoder()
                X_cat[c] = le.fit_transform(X_cat[c].astype(str)).astype(float)
            processed_parts.append(X_cat)
            encoded_info["label_encoded_cols"] = cat_cols

    X_processed = pd.concat(processed_parts, axis=1)
    X_processed.columns = [str(c) for c in X_processed.columns]

    metadata = {
        "n_rows_after": int(X_processed.shape[0]),
        "n_features_after": int(X_processed.shape[1]),
        "feature_names": X_processed.columns.tolist(),
        "class_labels": class_labels,
        "dropped_cols": cols_to_remove,
        "num_impute": num_impute_strategy,
        "cat_impute": cat_impute_strategy,
        "encoding": encoding_method,
        "scaling": scaling_method,
        "encoded_info": encoded_info,
    }
    return X_processed, y_encoded, metadata
