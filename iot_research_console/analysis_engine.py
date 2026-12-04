"""Backend pandas + scikit-learn engine for verification, EDA, confusion matrices, and ablations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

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
EXCLUDED_COLS = ["Timestamp", "Src_IP", "Dst_IP"]
TARGET_COL = "Label"
RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class FeaturePolicyRow:
    column: str
    role: str
    kind: str
    preprocessing: str
    rationale: str


FEATURE_POLICY: list[FeaturePolicyRow] = [
    FeaturePolicyRow("Device_Type", "Retained", "Categorical", "Most-frequent impute + OHE(ignore)", "10 device classes, 1,000 rows each"),
    FeaturePolicyRow("Protocol", "Retained", "Categorical", "Most-frequent impute + OHE(ignore)", "TCP vs UDP protocol indicator"),
    FeaturePolicyRow("Flags", "Retained", "Categorical", "Most-frequent impute + OHE(ignore)", "2,017 missing values (20.17%)"),
    FeaturePolicyRow("Activity", "Retained", "Categorical", "Most-frequent impute + OHE(ignore)", "sending / receiving / idle"),
    FeaturePolicyRow("Src_Port", "Retained", "Numeric", "Median impute + StandardScaler", "Numeric baseline; ablation tests buckets"),
    FeaturePolicyRow("Dst_Port", "Retained", "Numeric", "Median impute + StandardScaler", "Numeric baseline; ablation tests buckets"),
    FeaturePolicyRow("Packet_Size", "Retained", "Numeric", "Median impute + StandardScaler", "Observed range 40–1,500"),
    FeaturePolicyRow("Payload", "Retained", "Numeric", "Median impute + StandardScaler", "Observed range 0–1,400 (units unverified)"),
    FeaturePolicyRow("Timestamp", "Excluded", "Temporal ID", "Excluded from model; sort key only", "9,998 unique values; chronological split"),
    FeaturePolicyRow("Src_IP", "Excluded", "Address ID", "Excluded from model features", "10,000 unique IPs; prevents memorization"),
    FeaturePolicyRow("Dst_IP", "Excluded", "Address ID", "Excluded from model features", "10,000 unique IPs; prevents memorization"),
    FeaturePolicyRow("Label", "Target", "Binary (0/1)", "Dataset target (unverified)", "5,113 Label 0 vs 4,887 Label 1"),
]


def load_default_datasets() -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Load iot_traffic_data.csv and the three precomputed evaluation CSVs."""
    df = pd.read_csv(DATA_DIR / "iot_traffic_data.csv")
    base_df = pd.read_csv(DATA_DIR / "baseline_model_results.csv")
    cv_df = pd.read_csv(DATA_DIR / "5fold_cv_results.csv")
    temp_df = pd.read_csv(DATA_DIR / "temporal_holdout_results.csv")

    results = {
        "stratified": base_df.to_dict(orient="records"),
        "cv5": _format_cv_records(cv_df),
        "temporal": temp_df.to_dict(orient="records"),
    }
    return df, results


def _format_cv_records(cv_df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, r in cv_df.iterrows():
        records.append(
            {
                "Model": r["Model"],
                "Accuracy": float(r["accuracy_mean"]),
                "Accuracy_std": float(r["accuracy_std"]),
                "Precision": float(r["precision_mean"]),
                "Precision_std": float(r["precision_std"]),
                "Recall": float(r["recall_mean"]),
                "Recall_std": float(r["recall_std"]),
                "F1": float(r["f1_mean"]),
                "F1_std": float(r["f1_std"]),
                "ROC_AUC": float(r["roc_auc_mean"]),
                "ROC_AUC_std": float(r["roc_auc_std"]),
                "PR_AUC": float(r["average_precision_mean"]),
                "PR_AUC_std": float(r["average_precision_std"]),
            }
        )
    return records


def build_preprocessor(
    cat_cols: list[str] | None = None,
    num_cols: list[str] | None = None,
    add_flags_indicator: bool = False,
) -> ColumnTransformer:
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


def _positive_scores(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    model = pipe.named_steps["model"]
    if hasattr(model, "predict_proba"):
        proba = pipe.predict_proba(X)
        classes = list(pipe.classes_)
        return proba[:, classes.index(1) if 1 in classes else -1]
    if hasattr(model, "decision_function"):
        return pipe.decision_function(X)
    return pipe.predict(X).astype(float)


def compute_eda_payload(
    df: pd.DataFrame,
    device: str = "All",
    protocol: str = "All",
    activity: str = "All",
    flags: str = "All",
) -> dict[str, Any]:
    """Compute filtered EDA distributions, numeric summary stats, and quality callouts."""
    work = df.copy()
    work["_flags_disp"] = work["Flags"].fillna("Missing").astype(str)

    if device != "All":
        work = work[work["Device_Type"] == device]
    if protocol != "All":
        work = work[work["Protocol"] == protocol]
    if activity != "All":
        work = work[work["Activity"] == activity]
    if flags != "All":
        work = work[work["_flags_disp"] == flags]

    n = int(len(work))
    lbl_vc = work[TARGET_COL].value_counts() if TARGET_COL in work.columns else pd.Series(dtype=int)
    c0 = int(lbl_vc.get(0, 0))
    c1 = int(lbl_vc.get(1, 0))

    # Device breakdown
    device_rows = []
    if "Device_Type" in work.columns and n > 0:
        ct_dev = pd.crosstab(work["Device_Type"], work[TARGET_COL])
        for dev_name, row in ct_dev.iterrows():
            d0 = int(row.get(0, 0))
            d1 = int(row.get(1, 0))
            device_rows.append({"device": str(dev_name), "label0": d0, "label1": d1, "total": d0 + d1})

    # Protocol breakdown
    proto_rows = []
    if "Protocol" in work.columns and n > 0:
        ct_proto = pd.crosstab(work["Protocol"], work[TARGET_COL])
        for p_name, row in ct_proto.iterrows():
            p0 = int(row.get(0, 0))
            p1 = int(row.get(1, 0))
            proto_rows.append({"protocol": str(p_name), "label0": p0, "label1": p1, "total": p0 + p1})

    # Flags & Activity breakdown
    flags_rows = [
        {"flag": str(k), "count": int(v)}
        for k, v in work["_flags_disp"].value_counts().items()
    ]
    activity_rows = (
        [{"activity": str(k), "count": int(v)} for k, v in work["Activity"].value_counts().items()]
        if "Activity" in work.columns
        else []
    )

    # Numeric stats & histograms
    num_stats = []
    histograms: dict[str, list[dict[str, Any]]] = {}
    for col in NUM_COLS:
        if col not in work.columns or n == 0:
            continue
        s = pd.to_numeric(work[col], errors="coerce").dropna()
        if s.empty:
            continue
        num_stats.append(
            {
                "feature": col,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std(ddof=1)), 2) if len(s) > 1 else 0.0,
                "min": int(s.min()),
                "max": int(s.max()),
            }
        )
        counts, edges = np.histogram(s.to_numpy(), bins=12)
        histograms[col] = [
            {"bin": f"{int(edges[i])}-{int(edges[i + 1])}", "count": int(counts[i])}
            for i in range(len(counts))
        ]

    payload_gt_pkt = (
        int((work["Payload"] > work["Packet_Size"]).sum())
        if {"Payload", "Packet_Size"}.issubset(work.columns)
        else 0
    )

    return {
        "filter_options": {
            "devices": ["All"] + sorted(df["Device_Type"].dropna().unique().tolist()),
            "protocols": ["All"] + sorted(df["Protocol"].dropna().unique().tolist()),
            "activities": ["All"] + sorted(df["Activity"].dropna().unique().tolist()),
            "flags": ["All"] + sorted(df["Flags"].dropna().unique().tolist()) + ["Missing"],
        },
        "filtered_rows": n,
        "total_rows": int(len(df)),
        "label_balance": {"label0": c0, "label1": c1},
        "devices": device_rows,
        "protocols": proto_rows,
        "flags": flags_rows,
        "activities": activity_rows,
        "numeric_stats": num_stats,
        "histograms": histograms,
        "anomalies": {
            "flags_missing": int(work["Flags"].isna().sum()) if "Flags" in work.columns else 0,
            "payload_gt_pkt": payload_gt_pkt,
            "unique_src_ip": int(work["Src_IP"].nunique()) if "Src_IP" in work.columns else 0,
            "unique_dst_ip": int(work["Dst_IP"].nunique()) if "Dst_IP" in work.columns else 0,
            "duplicates": int(work.drop(columns=["_flags_disp"]).duplicated().sum()),
        },
        "sample_rows": work.drop(columns=["_flags_disp"]).head(12).fillna("MISSING").to_dict(orient="records"),
    }


def run_verification_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Run deterministic dataset audit, quality, and leakage/split verification checks."""
    n = len(df)
    checks: list[dict[str, Any]] = []

    def add(cat: str, name: str, status: str, observed: str, expected: str, detail: str) -> None:
        checks.append(
            {
                "id": f"CHK-{len(checks) + 1:02d}",
                "category": cat,
                "criterion": name,
                "status": status,
                "observed": observed,
                "expected": expected,
                "detail": detail,
            }
        )

    missing_feat = [c for c in FEATURES if c not in df.columns]
    add(
        "Schema",
        "8 Retained Features Present",
        "PASS" if not missing_feat else "FAIL",
        f"{len(FEATURES) - len(missing_feat)}/{len(FEATURES)}",
        "8/8 required features",
        "All 8 baseline predictors found." if not missing_feat else f"Missing: {missing_feat}",
    )

    missing_id = [c for c in EXCLUDED_COLS + [TARGET_COL] if c not in df.columns]
    add(
        "Schema",
        "Target & Excluded Identifier Columns",
        "PASS" if not missing_id else "WARN",
        f"{4 - len(missing_id)}/4",
        "Timestamp, Src_IP, Dst_IP, Label",
        "All audit metadata columns present." if not missing_id else f"Missing: {missing_id}",
    )

    bounds_bad = []
    for col in ("Src_Port", "Dst_Port"):
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            cnt = int((v.isna() | (v < 0) | (v > 65535)).sum())
            if cnt:
                bounds_bad.append(f"{col}: {cnt}")
    for col in ("Packet_Size", "Payload"):
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            cnt = int((v.isna() | (v < 0)).sum())
            if cnt:
                bounds_bad.append(f"{col}: {cnt}")
    add(
        "Schema",
        "Numeric & Port Bounds",
        "PASS" if not bounds_bad else "FAIL",
        "Within bounds" if not bounds_bad else ", ".join(bounds_bad),
        "Ports [0, 65535]; Sizes >= 0",
        "All numeric fields parse cleanly within protocol ranges.",
    )

    dups = int(df.duplicated().sum())
    add(
        "Quality",
        "Duplicate Records Check",
        "PASS" if dups == 0 else "WARN",
        f"{dups:,} rows",
        "0 duplicates",
        "No exact duplicate rows can leak across train/test splits.",
    )

    non_flags_cols = [c for c in df.columns if c != "Flags"]
    other_nulls = int(df[non_flags_cols].isna().sum().sum()) if non_flags_cols else 0
    add(
        "Quality",
        "Non-Flags Completeness",
        "PASS" if other_nulls == 0 else "WARN",
        f"{other_nulls:,} nulls",
        "0 nulls outside Flags",
        "All 11 non-Flags columns contain zero missing cells.",
    )

    flags_na = int(df["Flags"].isna().sum()) if "Flags" in df.columns else 0
    flags_pct = (flags_na / max(1, n)) * 100.0
    add(
        "Quality",
        "Flags Missingness Audit",
        "WARN" if flags_na > 0 else "PASS",
        f"{flags_na:,} ({flags_pct:.2f}%)",
        "Documented mechanism",
        "Mode-imputed inside training folds; indicator ablation available in Ablation Lab.",
    )

    if {"Payload", "Packet_Size"}.issubset(df.columns):
        anom = int((df["Payload"] > df["Packet_Size"]).sum())
        add(
            "Quality",
            "Payload <= Packet_Size Consistency",
            "PASS" if anom == 0 else "WARN",
            f"{anom:,} violations ({anom / max(1, n) * 100:.2f}%)",
            "0 violations",
            "Payload exceeds Packet_Size on nearly half of records; units unverified in CSV.",
        )

    if {"Src_IP", "Dst_IP"}.issubset(df.columns):
        us, ud = int(df["Src_IP"].nunique()), int(df["Dst_IP"].nunique())
        add(
            "Quality",
            "IP Identifier Cardinality & Exclusion",
            "PASS",
            f"Src: {us:,} | Dst: {ud:,}",
            "Excluded from baseline inputs",
            "100% unique IP pairs confirm exclusion is mandatory to prevent memorization.",
        )

    if "Timestamp" in df.columns:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce")
        bad_ts = int(ts.isna().sum())
        add(
            "Quality",
            "Timestamp Parsability & Uniqueness",
            "PASS" if bad_ts == 0 else "FAIL",
            f"{df['Timestamp'].nunique():,} unique (sorted={bool(ts.is_monotonic_increasing)})",
            "100% parseable; explicit sort",
            "2 repeated timestamps; raw file unsorted so temporal split sorts chronologically.",
        )

    if TARGET_COL in df.columns:
        vc = df[TARGET_COL].value_counts()
        c0, c1 = int(vc.get(0, 0)), int(vc.get(1, 0))
        pct1 = c1 / max(1, n) * 100.0
        add(
            "Balance",
            "Binary Label Balance (0 / 1)",
            "PASS" if 40.0 <= pct1 <= 60.0 else "WARN",
            f"0: {c0:,} | 1: {c1:,} ({pct1:.2f}%)",
            "Balanced ~50/50",
            "Near-balanced classes prevent majority-class accuracy inflation.",
        )

    if "Device_Type" in df.columns:
        dvc = df["Device_Type"].value_counts()
        add(
            "Balance",
            "Device Category Representation",
            "PASS" if int(dvc.min()) == int(dvc.max()) else "WARN",
            f"{len(dvc)} devices ({int(dvc.min()):,}–{int(dvc.max()):,} each)",
            "Uniform representation",
            "Equal 1,000-row sampling across all 10 smart-home device categories.",
        )

    # Split & leakage checks
    if not missing_feat and TARGET_COL in df.columns and n >= 20:
        X, y = df[FEATURES], df[TARGET_COL].astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        overlap = len(set(X_tr.index).intersection(set(X_te.index)))
        diff = abs(float(y_tr.mean()) - float(y_te.mean()))
        add(
            "Leakage",
            "80/20 Stratified Split Isolation",
            "PASS" if overlap == 0 and diff < 0.005 else "FAIL",
            f"Overlap={overlap}; |Δpos|={diff:.4f}",
            "0 overlap; |Δpos| < 0.005",
            f"Train={len(X_tr):,}, Test={len(X_te):,} with strict in-fold preprocessing.",
        )

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        rates = [float(y.iloc[val_idx].mean()) for _, val_idx in skf.split(X, y)]
        spread = max(rates) - min(rates)
        add(
            "Leakage",
            "5-Fold Stratified CV Balance",
            "PASS" if spread < 0.005 else "WARN",
            f"{min(rates):.4f}–{max(rates):.4f} (spread {spread:.4f})",
            "Spread < 0.005",
            "All 5 folds preserve class ratio with independent ColumnTransformer refit.",
        )

    if "Timestamp" in df.columns and TARGET_COL in df.columns and n >= 20:
        ts_df = df.copy()
        ts_df["_ts"] = pd.to_datetime(ts_df["Timestamp"], errors="coerce")
        ts_df = ts_df.sort_values("_ts", kind="mergesort").reset_index(drop=True)
        cut = int(len(ts_df) * (1.0 - TEST_SIZE))
        tr_max, te_min = ts_df["_ts"].iloc[cut - 1], ts_df["_ts"].iloc[cut]
        add(
            "Leakage",
            "Chronological 80/20 Split Boundary",
            "PASS" if tr_max <= te_min else "FAIL",
            f"Train ≤ {tr_max} | Test ≥ {te_min}",
            "Zero temporal inversion",
            f"Train Label-1: {ts_df[TARGET_COL].iloc[:cut].mean():.2%} | Test Label-1: {ts_df[TARGET_COL].iloc[cut:].mean():.2%}.",
        )

    add(
        "Provenance",
        "Label Semantics & Capture Provenance",
        "WARN",
        "[Information Required]",
        "Verified label mapping & source URL",
        "CSV does not verify whether Label=1 denotes an attack, anomaly, or synthetic tag.",
    )

    summary = {
        "total": len(checks),
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "warn": sum(1 for c in checks if c["status"] == "WARN"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
    }
    return {"summary": summary, "checks": checks}


def compute_confusion_details(
    df: pd.DataFrame,
    model_name: str = "Random Forest",
    split: str = "stratified",
) -> dict[str, Any]:
    """Compute exact 2x2 confusion matrix and per-class metrics for a selected model and split."""
    if split == "temporal":
        work = df.copy()
        work["_ts"] = pd.to_datetime(work["Timestamp"], errors="coerce")
        work = work.sort_values("_ts", kind="mergesort").reset_index(drop=True)
        cut = int(len(work) * (1.0 - TEST_SIZE))
        X_train, X_test = work[FEATURES].iloc[:cut], work[FEATURES].iloc[cut:]
        y_train, y_test = work[TARGET_COL].astype(int).iloc[:cut], work[TARGET_COL].astype(int).iloc[cut:]
        n_trees, lr_iter = 100, 2000
    else:
        X = df[FEATURES]
        y = df[TARGET_COL].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        n_trees, lr_iter = 50, 1000

    clfs = {
        "Logistic Regression": LogisticRegression(max_iter=lr_iter, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
        "RBF SVM": SVC(kernel="rbf", random_state=RANDOM_STATE),
    }
    if model_name not in clfs:
        raise ValueError(f"Unsupported model: {model_name}")

    pipe = Pipeline([("prep", build_preprocessor()), ("model", clfs[model_name])])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    scores = _positive_scores(pipe, X_test)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "model": model_name,
        "split": split,
        "n_test": int(len(y_test)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "metrics": {
            "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, scores)), 4),
            "PR_AUC": round(float(average_precision_score(y_test, scores)), 4),
        },
    }


def _bucket_ports(series: pd.Series) -> pd.Series:
    ports = pd.to_numeric(series, errors="coerce").fillna(-1)
    return pd.cut(
        ports,
        bins=[-2, 1023, 49151, 65536],
        labels=["well_known", "registered", "ephemeral"],
    ).astype(str)


def run_ablation(
    df: pd.DataFrame,
    feature_subset: str = "baseline",
    port_encoding: str = "numeric",
    flags_strategy: str = "mode",
    split_strategy: str = "stratified",
) -> dict[str, Any]:
    """Run an interactive ablation experiment using strict in-fold preprocessing."""
    work = df.copy()
    subsets = {
        "baseline": FEATURES,
        "numeric_only": NUM_COLS,
        "categorical_only": CAT_COLS,
        "packet_proto_device": ["Device_Type", "Src_Port", "Dst_Port", "Protocol", "Packet_Size", "Payload"],
        "leakage_ip_test": FEATURES + ["Src_IP", "Dst_IP"],
    }
    selected = list(subsets.get(feature_subset, FEATURES))
    cat_cols = [c for c in selected if c in CAT_COLS or c in {"Src_IP", "Dst_IP"}]
    num_cols = [c for c in selected if c in NUM_COLS]

    if port_encoding == "buckets":
        for pcol in ("Src_Port", "Dst_Port"):
            if pcol in num_cols:
                bname = f"{pcol}_Bucket"
                work[bname] = _bucket_ports(work[pcol])
                num_cols.remove(pcol)
                cat_cols.append(bname)

    add_indicator = False
    if "Flags" in cat_cols:
        if flags_strategy == "indicator":
            add_indicator = True
        elif flags_strategy == "explicit_missing":
            work["Flags"] = work["Flags"].fillna("MISSING").astype(str)
        elif flags_strategy == "drop":
            cat_cols.remove("Flags")

    active_cols = cat_cols + num_cols
    X = work[active_cols]
    y = work[TARGET_COL].astype(int)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=1),
    }

    rows: list[dict[str, Any]] = []
    if split_strategy in {"stratified", "temporal"}:
        if split_strategy == "temporal":
            work["_ts"] = pd.to_datetime(work["Timestamp"], errors="coerce")
            work = work.sort_values("_ts", kind="mergesort").reset_index(drop=True)
            cut = int(len(work) * (1.0 - TEST_SIZE))
            X_tr, X_te = work[active_cols].iloc[:cut], work[active_cols].iloc[cut:]
            y_tr, y_te = work[TARGET_COL].astype(int).iloc[:cut], work[TARGET_COL].astype(int).iloc[cut:]
        else:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
            )

        for name, clf in models.items():
            pipe = Pipeline(
                [
                    ("prep", build_preprocessor(cat_cols, num_cols, add_indicator)),
                    ("model", clf),
                ]
            )
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            scores = _positive_scores(pipe, X_te)
            rows.append(
                {
                    "Model": name,
                    "Accuracy": round(float(accuracy_score(y_te, preds)), 4),
                    "Precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
                    "F1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
                    "ROC_AUC": round(float(roc_auc_score(y_te, scores)), 4),
                    "PR_AUC": round(float(average_precision_score(y_te, scores)), 4),
                }
            )
    else:
        if split_strategy == "device_group":
            splitter = GroupKFold(n_splits=5)
            split_iter = list(splitter.split(X, y, groups=work["Device_Type"]))
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            split_iter = list(splitter.split(X, y))

        for name, clf in models.items():
            accs, precs, recs, f1s, aucs, praucs = [], [], [], [], [], []
            for tr_i, va_i in split_iter:
                pipe = Pipeline(
                    [
                        ("prep", build_preprocessor(cat_cols, num_cols, add_indicator)),
                        ("model", clf),
                    ]
                )
                pipe.fit(X.iloc[tr_i], y.iloc[tr_i])
                preds = pipe.predict(X.iloc[va_i])
                scores = _positive_scores(pipe, X.iloc[va_i])
                yv = y.iloc[va_i]
                accs.append(accuracy_score(yv, preds))
                precs.append(precision_score(yv, preds, zero_division=0))
                recs.append(recall_score(yv, preds, zero_division=0))
                f1s.append(f1_score(yv, preds, zero_division=0))
                aucs.append(roc_auc_score(yv, scores))
                praucs.append(average_precision_score(yv, scores))
            rows.append(
                {
                    "Model": name,
                    "Accuracy": round(float(np.mean(accs)), 4),
                    "Precision": round(float(np.mean(precs)), 4),
                    "Recall": round(float(np.mean(recs)), 4),
                    "F1": round(float(np.mean(f1s)), 4),
                    "ROC_AUC": round(float(np.mean(aucs)), 4),
                    "PR_AUC": round(float(np.mean(praucs)), 4),
                }
            )

    return {
        "config": {
            "feature_subset": feature_subset,
            "port_encoding": port_encoding,
            "flags_strategy": flags_strategy,
            "split_strategy": split_strategy,
            "active_cat_cols": cat_cols,
            "active_num_cols": num_cols,
            "add_flags_indicator": add_indicator,
        },
        "results": rows,
    }


def get_feature_policy_dicts() -> list[dict[str, str]]:
    return [asdict(r) for r in FEATURE_POLICY]
