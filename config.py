"""
Global configuration for 'From Predictive ML to Agentic Credibility Assessment'.
No MLOps or DevOps dependencies — purely ML, DL, XAI, and Agentic AI research.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PAPERS_FILE = DATA_DIR / "papers.json"
EXPERIMENTS_FILE = DATA_DIR / "experiments.json"

TRAINING_PERCENTAGES = [10, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90]

ML_MODEL_NAMES = [
    "Logistic Regression",
    "Gaussian Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "AdaBoost",
    "Gradient Boosting",
]

DL_MODEL_NAMES = [
    "ANN",
    "CNN",
    "LSTM",
    "GRU",
    "CNN-LSTM",
    "Bidirectional LSTM",
]

BALANCING_METHODS = [
    "Original (Imbalanced)",
    "SMOTE",
    "Random Oversampling",
    "Random Undersampling",
    "Class Weight Adjustment",
]

MODEL_COLOR_MAP = {
    "Logistic Regression": "#1f77b4",
    "Gaussian Naive Bayes": "#ff7f0e",
    "Decision Tree": "#2ca02c",
    "Random Forest": "#d62728",
    "K-Nearest Neighbors": "#9467bd",
    "Support Vector Machine": "#8c564b",
    "AdaBoost": "#e377c2",
    "Gradient Boosting": "#7f7f7f",
    "ANN": "#17becf",
    "CNN": "#bcbd22",
    "LSTM": "#005f73",
    "GRU": "#ae2012",
    "CNN-LSTM": "#ca6702",
    "Bidirectional LSTM": "#3a0ca3",
}

NAV_SECTIONS = [
    "Dashboard Overview",
    "Dataset Management",
    "Research Paper Management",
    "Data Preprocessing",
    "Machine Learning Experiments",
    "Deep Learning Experiments",
    "Training and Testing",
    "Class Balancing",
    "Model Comparison",
    "Explainable AI",
    "Agentic AI",
    "Credibility Assessment",
    "Research Reports",
]

DL_ARCHITECTURAL_NOTES = {
    "ANN": (
        "Multi-Layer Perceptron (MLP) is naturally suited for tabular financial data. "
        "It learns non-linear feature interactions across independent rows without "
        "imposing artificial spatial or temporal ordering."
    ),
    "CNN": (
        "1D-CNN treats the ordered feature vector as a 1D spatial signal. While it can "
        "capture local feature combinations via sliding kernels, tabular columns have "
        "no inherent spatial locality—reordering columns changes learned filters."
    ),
    "LSTM": (
        "LSTM is designed for sequential/time-series data with temporal dependencies. "
        "Applied to flat tabular loan rows, there is no true temporal progression between "
        "columns like Income and Age, making recurrent gates less inductive than MLPs or trees."
    ),
    "GRU": (
        "GRU simplifies LSTM gating for faster convergence on sequences. Like LSTM, "
        "its recurrence over tabular feature indices assumes an artificial order "
        "across independent attributes."
    ),
    "CNN-LSTM": (
        "Combines 1D convolution feature extraction with recurrent aggregation. On static "
        "tabular loan data, this hybrid architecture introduces higher parameter count "
        "and longer training time without true sequential signal to exploit."
    ),
    "Bidirectional LSTM": (
        "Processes the artificial feature sequence in both forward and backward directions "
        "to reduce directional ordering bias, though true longitudinal borrower history "
        "(multi-month payment sequences) would be required to unlock its full advantage."
    ),
}
