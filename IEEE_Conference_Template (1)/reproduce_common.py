"""Shared preprocessing, model configuration, and reporting helpers for reproducible experiments."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR.parent / "iot_research_console" / "data" / "iot_traffic_data.csv"

FEATURES = [
    "Device_Type",
    "Src_Port",
    "Dst_Port",
    "Protocol",
    "Packet_Size",
    "Flags",
    "Payload",
    "Activity",
]
CAT_COLS = ["Device_Type", "Protocol", "Flags", "Activity"]
NUM_COLS = ["Src_Port", "Dst_Port", "Packet_Size", "Payload"]
TARGET_COL = "Label"
RANDOM_STATE = 42


def print_environment_info() -> None:
    """Print runtime environment versions for reproducibility tracking."""
    print(
        f"Environment: Python {platform.python_version()} | "
        f"pandas {pd.__version__} | numpy {np.__version__} | "
        f"scikit-learn {sklearn.__version__}"
    )


def load_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the supplied smart-home IoT traffic CSV from a relative default or explicit path."""
    path = Path(csv_path) if csv_path else DEFAULT_CSV
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def build_preprocessor(
    cat_cols: list[str] | None = None,
    num_cols: list[str] | None = None,
    add_flags_indicator: bool = False,
) -> ColumnTransformer:
    """Create strict in-fold imputation, encoding, and scaling transformer."""
    active_cat = cat_cols if cat_cols is not None else CAT_COLS
    active_num = num_cols if num_cols is not None else NUM_COLS
    transformers: list[tuple[str, Any, list[str]]] = []
    if active_cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent", add_indicator=add_flags_indicator)),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                active_cat,
            )
        )
    if active_num:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                active_num,
            )
        )
    return ColumnTransformer(transformers)


def build_models(
    n_trees: int = 50,
    lr_iter: int = 1000,
    include_svm: bool = True,
) -> dict[str, Any]:
    """Return baseline classifier dictionary with fixed random_state=42."""
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=lr_iter, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
    }
    if include_svm:
        models["RBF SVM"] = SVC(kernel="rbf", random_state=RANDOM_STATE)
    return models


def positive_scores(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class score via predict_proba or decision_function."""
    model = pipe.named_steps["model"]
    if hasattr(model, "predict_proba"):
        proba = pipe.predict_proba(X)
        classes = list(pipe.classes_)
        return proba[:, classes.index(1) if 1 in classes else -1]
    if hasattr(model, "decision_function"):
        return pipe.decision_function(X)
    return pipe.predict(X).astype(float)


def compute_metrics(y_true: Any, preds: Any, scores: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, ROC_AUC, and PR_AUC."""
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, scores)),
        "PR_AUC": float(average_precision_score(y_true, scores)),
    }
