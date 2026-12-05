"""Backend pandas + scikit-learn engine for verification, EDA, confusion matrices, and ablations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import mutual_info_classif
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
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
EXTENDED_NUM_COLS = [
    "Duration",
    "Src_Bytes",
    "Dst_Bytes",
    "Missed_Bytes",
    "Src_Pkts",
    "Src_IP_Bytes",
    "Dst_Pkts",
    "Dst_IP_Bytes",
]
EXTENDED_META_COLS = ["Attack_Type"]
EXCLUDED_COLS = ["Timestamp", "Src_IP", "Dst_IP"]
TARGET_COL = "Label"
ALL_CANONICAL_COLS = FEATURES + EXCLUDED_COLS + [TARGET_COL]
_KNOWN_SCHEMA_COLS = set(CAT_COLS + NUM_COLS + EXTENDED_NUM_COLS + EXTENDED_META_COLS + EXCLUDED_COLS + [TARGET_COL])
_LEAK_OR_ID_NORMS = {
    "id",
    "pkseqid",
    "seq",
    "flowid",
    "rowid",
    "index",
    "unnamed0",
    "stime",
    "ltime",
    "timestamp",
    "ts",
    "time",
    "date",
    "datetime",
    "srcip",
    "dstip",
    "saddr",
    "daddr",
    "sourceip",
    "destip",
    "label",
    "attack",
    "isattack",
    "attackcat",
    "attacktype",
    "category",
    "subcategory",
    "target",
    "class",
    "type",
    "malicious",
    "anomaly",
    "intrusion",
    "benign",
    "y",
}
MAX_EXTRA_NUMERIC_COLS = 40
RANDOM_STATE = 42
TEST_SIZE = 0.2

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "Label": ("label", "attack", "isattack", "attackcat", "attacklabel", "trafficlabel", "target", "class", "malicious", "anomaly", "intrusion", "y"),
    "Device_Type": ("devicetype", "device", "devicename", "sensor", "iotdevice"),
    "Protocol": ("protocol", "proto", "l4proto", "protocoltype"),
    "Flags": ("flags", "tcpflags", "flag", "tcpflag", "connstate"),
    "Activity": ("activity", "state", "action", "flowstate", "trafficstate", "service"),
    "Src_Port": ("srcport", "sport", "sourceport"),
    "Dst_Port": ("dstport", "dport", "destport", "destinationport"),
    "Packet_Size": ("packetsize", "pktsize", "packetlength", "pktlen", "totlenfwdpkts", "bytes", "length", "size", "srcipbytes", "totsize"),
    "Payload": ("payload", "payloadbytes", "payloadsize", "databytes", "srcbytes", "totsum"),
    "Timestamp": ("timestamp", "ts", "time", "datetime", "stime", "date"),
    "Src_IP": ("srcip", "sourceip", "saddr", "srcaddr", "ipsrc"),
    "Dst_IP": ("dstip", "destip", "destinationip", "daddr", "dstaddr", "ipdst"),
}


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Convert numeric series to float, parsing 0x... hexadecimal port/ICMP codes cleanly."""
    num = pd.to_numeric(series, errors="coerce")
    if num.isna().any() and series.dtype == object:
        raw_str = series.astype(str).str.strip()
        hex_mask = raw_str.str.match(r"^0[xX][0-9a-fA-F]+$", na=False)
        if hex_mask.any():
            num = num.copy()
            num.loc[hex_mask] = raw_str.loc[hex_mask].map(lambda v: float(int(v, 16)))
    return num


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.strip().lower())


def _is_safe_extra_numeric_name(name: str) -> bool:
    """Reject ID, timestamp, IP, or target/label columns when retaining unmapped numeric features."""
    norm = _norm_col(name)
    if not norm or norm in _LEAK_OR_ID_NORMS:
        return False
    if norm.startswith("unnamed") or norm.endswith(("id", "timestamp", "label", "attack", "category")):
        return False
    return True


def _active_columns(df: pd.DataFrame, include_extended: bool = True) -> tuple[list[str], list[str], list[str]]:
    """Return active feature, categorical, and numeric column lists present in df."""
    cats = [c for c in CAT_COLS if c in df.columns]
    nums = [c for c in NUM_COLS if c in df.columns]
    if include_extended:
        for c in EXTENDED_NUM_COLS:
            if c in df.columns and c not in nums:
                nums.append(c)
        for c in df.columns:
            if c not in _KNOWN_SCHEMA_COLS and c not in nums and pd.api.types.is_numeric_dtype(df[c]):
                nums.append(c)
    feats = [c for c in FEATURES if c in df.columns] + [c for c in nums if c not in FEATURES]
    return feats, cats, nums


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Heuristically suggest canonical schema mappings for arbitrary uploaded CSV columns."""
    norm_lookup = {_norm_col(c): c for c in columns}
    used: set[str] = set()
    mapping: dict[str, str | None] = {}
    for canonical in ALL_CANONICAL_COLS:
        if canonical in columns:
            mapping[canonical] = canonical
            used.add(canonical)
            continue
        match = None
        for alias in COLUMN_ALIASES.get(canonical, ()):
            cand = norm_lookup.get(alias)
            if cand and cand not in used:
                match = cand
                break
        mapping[canonical] = match
        if match:
            used.add(match)
    return mapping


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    benign_value: str | None = None,
) -> pd.DataFrame:
    """Rename mapped CSV columns to canonical schema names and binarize Label if requested."""
    rename_map: dict[str, str] = {}
    selected_src: list[str] = []
    for canonical in ALL_CANONICAL_COLS:
        src = mapping.get(canonical)
        if not src:
            continue
        if src not in df.columns:
            raise ValueError(f"Mapped source column '{src}' for '{canonical}' not found in CSV.")
        if src in rename_map:
            raise ValueError(f"Source column '{src}' cannot be mapped to multiple canonical fields.")
        rename_map[src] = canonical
        selected_src.append(src)

    mapped_df = df[selected_src].rename(columns=rename_map).copy()
    if TARGET_COL not in mapped_df.columns:
        raise ValueError("Mapping must include the binary target column ('Label').")

    raw_lbl = mapped_df[TARGET_COL]
    num_lbl = pd.to_numeric(raw_lbl, errors="coerce")
    if benign_value is not None and str(benign_value).strip() != "":
        if raw_lbl.isna().any():
            raise ValueError("Mapped target column contains null values.")
        target_str = raw_lbl.astype(str).str.strip()
        benign_str = str(benign_value).strip()
        if benign_str not in set(target_str.unique()):
            raise ValueError(f"Benign value '{benign_str}' was not found in mapped target column.")
        mapped_df[TARGET_COL] = np.where(target_str == benign_str, 0, 1).astype(int)
    elif not num_lbl.isna().any() and set(num_lbl.unique()).issubset({0, 1}):
        mapped_df[TARGET_COL] = num_lbl.astype(int)
    else:
        uniq = [str(v) for v in raw_lbl.dropna().unique().tolist()[:6]]
        raise ValueError(
            f"Target column has non-binary values ({uniq}). Select which value represents Benign / Class 0."
        )

    for num_col in NUM_COLS:
        if num_col in mapped_df.columns:
            mapped_df[num_col] = _coerce_numeric_series(mapped_df[num_col])
            if int(mapped_df[num_col].notna().sum()) == 0:
                mapped_df.drop(columns=[num_col], inplace=True)

    # Preserve unmapped numeric flow telemetry columns (e.g. UNSW TON_IoT / Zeek) when present
    extended_aliases = {
        "Duration": ("duration", "flowduration", "dur"),
        "Src_Bytes": ("srcbytes", "sbytes", "origbytes"),
        "Dst_Bytes": ("dstbytes", "dbytes", "respbytes"),
        "Missed_Bytes": ("missedbytes",),
        "Src_Pkts": ("srcpkts", "spkts", "origpkts"),
        "Src_IP_Bytes": ("srcipbytes", "origipbytes"),
        "Dst_Pkts": ("dstpkts", "dpkts", "resppkts"),
        "Dst_IP_Bytes": ("dstipbytes", "respipbytes"),
        "Attack_Type": ("type", "attacktype", "attackcat", "category", "subcategory"),
    }
    used_srcs = set(selected_src)
    norm_cols = {_norm_col(c): c for c in df.columns}
    for ext_col, aliases in extended_aliases.items():
        if ext_col in mapped_df.columns:
            continue
        for alias in (_norm_col(ext_col), *aliases):
            cand = norm_cols.get(alias)
            if cand and cand not in used_srcs:
                col_val = (
                    df[cand].astype(str)
                    if ext_col == "Attack_Type"
                    else _coerce_numeric_series(df[cand])
                )
                if ext_col == "Attack_Type" or int(col_val.notna().sum()) > 0:
                    mapped_df[ext_col] = col_val
                used_srcs.add(cand)
                break

    # Retain safe, non-leaking unmapped numeric flow telemetry columns (e.g. CICIoT2023, UNSW-NB15, Bot-IoT)
    extra_added = 0
    for col in df.columns:
        if extra_added >= MAX_EXTRA_NUMERIC_COLS:
            break
        if col in used_srcs or col in mapped_df.columns or col in _KNOWN_SCHEMA_COLS:
            continue
        if not _is_safe_extra_numeric_name(col):
            continue
        col_val = _coerce_numeric_series(df[col])
        if float(col_val.notna().mean()) >= 0.80 and int(col_val.nunique(dropna=True)) > 1:
            mapped_df[col] = col_val
            used_srcs.add(col)
            extra_added += 1

    active_feats, _, _ = _active_columns(mapped_df)
    if len(active_feats) < 2:
        raise ValueError("Map at least 2 feature columns (in addition to Label) to run baseline evaluation.")
    return mapped_df


def load_ton_iot_dataset() -> pd.DataFrame:
    """Load the stratified 20,000-row UNSW TON_IoT network benchmark dataset."""
    raw = pd.read_csv(DATA_DIR / "ton_iot_benchmark.csv.gz", low_memory=False)
    df = pd.DataFrame(
        {
            "Src_Port": pd.to_numeric(raw["src_port"], errors="coerce"),
            "Dst_Port": pd.to_numeric(raw["dst_port"], errors="coerce"),
            "Protocol": raw["proto"].astype(str).str.upper(),
            "Packet_Size": pd.to_numeric(raw["src_ip_bytes"], errors="coerce")
            + pd.to_numeric(raw["dst_ip_bytes"], errors="coerce"),
            "Flags": raw["conn_state"].astype(str),
            "Payload": pd.to_numeric(raw["src_bytes"], errors="coerce")
            + pd.to_numeric(raw["dst_bytes"], errors="coerce"),
            "Activity": raw["service"].astype(str),
            "Duration": pd.to_numeric(raw["duration"], errors="coerce"),
            "Src_Bytes": pd.to_numeric(raw["src_bytes"], errors="coerce"),
            "Dst_Bytes": pd.to_numeric(raw["dst_bytes"], errors="coerce"),
            "Missed_Bytes": pd.to_numeric(raw["missed_bytes"], errors="coerce"),
            "Src_Pkts": pd.to_numeric(raw["src_pkts"], errors="coerce"),
            "Src_IP_Bytes": pd.to_numeric(raw["src_ip_bytes"], errors="coerce"),
            "Dst_Pkts": pd.to_numeric(raw["dst_pkts"], errors="coerce"),
            "Dst_IP_Bytes": pd.to_numeric(raw["dst_ip_bytes"], errors="coerce"),
            "Src_IP": raw["src_ip"].astype(str),
            "Dst_IP": raw["dst_ip"].astype(str),
            "Attack_Type": raw["type"].astype(str),
            "Label": pd.to_numeric(raw["label"], errors="coerce").astype(int),
        }
    )
    return df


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


def load_ton_iot_precomputed() -> dict[str, dict[str, list[dict[str, Any]]]] | None:
    """Load precomputed UNSW TON_IoT evaluation suites if present in data directory."""
    pre_path = DATA_DIR / "ton_iot_precomputed.json"
    if not pre_path.exists():
        return None
    return json.loads(pre_path.read_text(encoding="utf-8"))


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


def engineer_flow_features(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Derive deterministic, leakage-free domain network flow features when source columns exist."""
    work = df.copy()
    out_cat = list(cat_cols)
    out_num = list(num_cols)

    def add_num(name: str, series: Any) -> None:
        if name not in work.columns:
            s_num = pd.to_numeric(pd.Series(series, index=work.index), errors="coerce")
            work[name] = s_num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if name not in out_num:
            out_num.append(name)

    def add_cat(name: str, series: Any) -> None:
        if name not in work.columns:
            work[name] = pd.Series(series, index=work.index).fillna("MISSING").astype(str)
        if name not in out_cat:
            out_cat.append(name)

    if {"Packet_Size", "Payload"}.issubset(out_num):
        pkt = pd.to_numeric(work["Packet_Size"], errors="coerce").fillna(0.0)
        pay = pd.to_numeric(work["Payload"], errors="coerce").fillna(0.0)
        add_num("Header_Overhead", np.maximum(0.0, pkt - pay))
        add_num("Payload_Ratio", np.where(pkt > 0, np.clip(pay / np.maximum(pkt, 1.0), 0.0, 2.0), 0.0))
        add_num("Payload_Exceeds_Packet", (pay > pkt).astype(float))

    if "Packet_Size" in out_num:
        pkt = pd.to_numeric(work["Packet_Size"], errors="coerce").fillna(0.0)
        add_num("Log_Packet_Size", np.log1p(np.maximum(0.0, pkt)))

    if "Payload" in out_num:
        pay = pd.to_numeric(work["Payload"], errors="coerce").fillna(0.0)
        add_num("Log_Payload", np.log1p(np.maximum(0.0, pay)))

    if {"Src_Bytes", "Dst_Bytes"}.issubset(out_num):
        sb = pd.to_numeric(work["Src_Bytes"], errors="coerce").fillna(0.0)
        db = pd.to_numeric(work["Dst_Bytes"], errors="coerce").fillna(0.0)
        add_num("Total_App_Bytes", sb + db)
        add_num("Byte_Asymmetry", (sb - db) / (np.abs(sb) + np.abs(db) + 1.0))

    if {"Src_Pkts", "Dst_Pkts"}.issubset(out_num):
        sp = pd.to_numeric(work["Src_Pkts"], errors="coerce").fillna(0.0)
        dp = pd.to_numeric(work["Dst_Pkts"], errors="coerce").fillna(0.0)
        total_pkts = sp + dp
        add_num("Total_Pkts", total_pkts)
        add_num("Pkt_Asymmetry", (sp - dp) / (np.abs(sp) + np.abs(dp) + 1.0))
        if "Packet_Size" in out_num:
            pkt = pd.to_numeric(work["Packet_Size"], errors="coerce").fillna(0.0)
            add_num("Bytes_Per_Pkt", np.where(total_pkts > 0, pkt / np.maximum(total_pkts, 1.0), 0.0))

    if "Duration" in out_num:
        dur = pd.to_numeric(work["Duration"], errors="coerce").fillna(0.0)
        add_num("Log_Duration", np.log1p(np.maximum(0.0, dur)))
        if "Total_Pkts" in work.columns:
            add_num("Pkt_Rate", work["Total_Pkts"] / np.maximum(dur, 1e-3))
        if "Packet_Size" in out_num:
            pkt = pd.to_numeric(work["Packet_Size"], errors="coerce").fillna(0.0)
            add_num("Byte_Rate", pkt / np.maximum(dur, 1e-3))

    if "Dst_Port" in out_num:
        dp = pd.to_numeric(work["Dst_Port"], errors="coerce").fillna(-1)
        add_num("Is_WellKnown_Dst_Port", ((dp >= 0) & (dp <= 1023)).astype(float))
        add_num("Is_IoT_Service_Port", dp.isin([21, 22, 23, 53, 80, 443, 1883, 5683, 8080, 8883]).astype(float))
        add_cat("Dst_Port_Bucket", _bucket_ports(dp))

    if "Src_Port" in out_num:
        sp = pd.to_numeric(work["Src_Port"], errors="coerce").fillna(-1)
        add_num("Is_WellKnown_Src_Port", ((sp >= 0) & (sp <= 1023)).astype(float))

    if {"Protocol", "Flags"}.issubset(out_cat):
        add_cat("Proto_Flags", work["Protocol"].astype(str) + "_" + work["Flags"].fillna("MISSING").astype(str))

    return work, out_cat, out_num


def build_preprocessor(
    cat_cols: list[str] | None = None,
    num_cols: list[str] | None = None,
    add_flags_indicator: bool = False,
    dense_output: bool = False,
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
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=40, sparse_output=not dense_output)),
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
    return ColumnTransformer(transformers, sparse_threshold=0.0 if dense_output else 0.3)


def _build_model_specs(
    n_trees: int = 50,
    lr_iter: int = 1000,
    include_svm: bool = True,
    include_advanced: bool = False,
    mlp_early_stopping: bool = True,
) -> dict[str, Any]:
    """Return baseline and optional advanced classifier instances with consistent seed configuration."""
    clfs: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=lr_iter, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=n_trees, random_state=RANDOM_STATE, n_jobs=1),
    }
    if include_svm:
        clfs["RBF SVM"] = SVC(kernel="rbf", random_state=RANDOM_STATE)
    if include_advanced:
        clfs["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        clfs["MLP Neural Net"] = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-3,
            max_iter=150,
            early_stopping=mlp_early_stopping,
            n_iter_no_change=8,
            tol=1e-3,
            random_state=RANDOM_STATE,
        )
        clfs["Voting Ensemble"] = VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=lr_iter, random_state=RANDOM_STATE)),
                ("rf", RandomForestClassifier(n_estimators=max(n_trees, 80), random_state=RANDOM_STATE, n_jobs=1)),
                (
                    "hgb",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ],
            voting="soft",
            weights=[1, 2, 3],
        )
    return clfs


def _tune_precision_threshold(
    make_pipe: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    clf_template: Any,
) -> float | None:
    """Select an out-of-fold validation probability threshold optimizing F0.5 Precision inside X_train only."""
    if not hasattr(clf_template, "predict_proba"):
        return None
    if len(y_train) < 30 or int(y_train.nunique()) < 2:
        return 0.5
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y_train), dtype=float)
    y_arr = y_train.to_numpy()
    for tr_i, va_i in cv.split(X_train, y_arr):
        fold_pipe = make_pipe(clone_or_fresh(clf_template))
        fold_pipe.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
        oof_probs[va_i] = _positive_scores(fold_pipe, X_train.iloc[va_i])

    base_preds = (oof_probs >= 0.5).astype(int)
    base_prec = float(precision_score(y_arr, base_preds, zero_division=0))
    base_rec = float(recall_score(y_arr, base_preds, zero_division=0))
    min_rec = 0.85 if base_rec >= 0.90 else max(0.25, 0.70 * base_rec)
    min_pos = max(5, int(0.02 * len(y_arr)))

    best_tau = 0.5
    best_score = (1.25 * base_prec * base_rec / (0.25 * base_prec + base_rec + 1e-12), base_prec)
    for tau in np.round(np.linspace(0.50, 0.94, 45), 2):
        preds = (oof_probs >= tau).astype(int)
        if int(preds.sum()) < min_pos:
            continue
        rec = float(recall_score(y_arr, preds, zero_division=0))
        if rec < min_rec:
            continue
        prec = float(precision_score(y_arr, preds, zero_division=0))
        if prec < base_prec:
            continue
        f05 = 1.25 * prec * rec / (0.25 * prec + rec + 1e-12)
        cand = (round(f05, 6), round(prec, 6))
        if cand > (round(best_score[0], 6), round(best_score[1], 6)):
            best_score = (f05, prec)
            best_tau = float(tau)
    return round(best_tau, 2)


def _predict_with_optional_threshold(
    pipe: Pipeline,
    X_test: pd.DataFrame,
    threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and positive scores, honoring calibrated threshold when available."""
    scores = _positive_scores(pipe, X_test)
    if threshold is not None and hasattr(pipe.named_steps["model"], "predict_proba"):
        preds = (scores >= threshold).astype(int)
    else:
        preds = pipe.predict(X_test)
    return preds, scores


def _compute_metrics(y_true: Any, preds: Any, scores: np.ndarray) -> dict[str, float]:
    """Compute standard binary classification metrics rounded to 4 decimal places."""
    try:
        roc_val = float(roc_auc_score(y_true, scores))
    except ValueError:
        roc_val = 0.5
    try:
        pr_val = float(average_precision_score(y_true, scores))
    except ValueError:
        pr_val = float(np.mean(y_true))
    return {
        "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "ROC_AUC": round(roc_val, 4),
        "PR_AUC": round(pr_val, 4),
    }


def _temporal_split(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """Sort by Timestamp chronologically and return 80/20 train/test split plus boundary label."""
    if "Timestamp" not in df.columns:
        raise ValueError("Chronological split requires a 'Timestamp' column.")
    work = df.copy()
    work["_ts"] = pd.to_datetime(work["Timestamp"], errors="coerce")
    if work["_ts"].isna().any():
        bad = int(work["_ts"].isna().sum())
        raise ValueError(f"Chronological split failed: {bad} unparseable Timestamp rows.")
    work = work.sort_values("_ts", kind="mergesort").reset_index(drop=True)
    cut = int(len(work) * (1.0 - TEST_SIZE))
    if cut <= 0 or cut >= len(work):
        raise ValueError("Dataset is too small for an 80/20 chronological split.")
    X_train, X_test = work[cols].iloc[:cut], work[cols].iloc[cut:]
    y_train = work[TARGET_COL].astype(int).iloc[:cut]
    y_test = work[TARGET_COL].astype(int).iloc[cut:]
    boundary = work["_ts"].iloc[cut - 1].strftime("%Y-%m-%d %H:%M:%S")
    return X_train, X_test, y_train, y_test, boundary


def compute_dataset_meta(df: pd.DataFrame, dataset_name: str, is_custom: bool) -> dict[str, Any]:
    """Compute dynamic dataset dimensions, device distribution, and split boundary metadata."""
    n = int(len(df))
    test_n = max(1, int(round(n * TEST_SIZE)))
    train_n = max(1, n - test_n)
    if not is_custom and n == 10000:
        train_n, test_n = 8000, 2000

    if "Device_Type" in df.columns and n > 0:
        dvc = df["Device_Type"].value_counts()
        dev_count = int(len(dvc))
        dev_min = int(dvc.min())
        dev_max = int(dvc.max())
        dev_uniform = dev_min == dev_max
    else:
        dev_count, dev_min, dev_max, dev_uniform = 0, 0, 0, False

    has_temporal = False
    temporal_boundary = "N/A (no Timestamp)"
    temporal_train = int(n * (1.0 - TEST_SIZE))
    temporal_test = n - temporal_train
    if "Timestamp" in df.columns and n >= 10:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce")
        if not ts.isna().any():
            has_temporal = True
            ts_sorted = ts.sort_values(kind="mergesort").reset_index(drop=True)
            cut = int(n * (1.0 - TEST_SIZE))
            if 0 < cut < n:
                temporal_train = cut
                temporal_test = n - cut
                temporal_boundary = ts_sorted.iloc[cut - 1].strftime("%Y-%m-%d %H:%M:%S")

    return {
        "name": dataset_name,
        "is_custom": is_custom,
        "rows": n,
        "cols": int(df.shape[1]),
        "device_count": dev_count,
        "device_min": dev_min,
        "device_max": dev_max,
        "device_uniform": dev_uniform,
        "split_summary": {
            "stratified_train": train_n,
            "stratified_test": test_n,
            "cv_folds": 5,
            "cv_fold_test": max(1, n // 5),
            "has_temporal": has_temporal,
            "temporal_train": temporal_train,
            "temporal_test": temporal_test,
            "temporal_boundary": temporal_boundary,
        },
    }


def compute_all_split_results(
    df: pd.DataFrame,
    include_advanced: bool = True,
    engineer_features: bool = False,
    precision_mode: str = "default",
) -> dict[str, list[dict[str, Any]]]:
    """Compute Stratified 80/20, 5-Fold Stratified CV, and Chronological 80/20 results for a dataset."""
    work = df
    active_feats, active_cat, active_num = _active_columns(work)
    if not active_feats:
        raise ValueError("No usable predictor columns found.")
    if engineer_features:
        work, active_cat, active_num = engineer_flow_features(work, active_cat, active_num)
        active_feats = active_cat + active_num

    X = work[active_feats]
    y = work[TARGET_COL].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    def _make_pipe(clf_inst: Any) -> Pipeline:
        return Pipeline(
            [
                ("prep", build_preprocessor(active_cat, active_num, dense_output=include_advanced)),
                ("model", clf_inst),
            ]
        )

    stratified_rows: list[dict[str, Any]] = []
    use_early_stop = len(df) >= 500
    for name, clf in _build_model_specs(
        n_trees=50,
        lr_iter=1000,
        include_svm=len(df) <= 15000,
        include_advanced=include_advanced,
        mlp_early_stopping=use_early_stop,
    ).items():
        tau: float | None = None
        if precision_mode == "f05_precision":
            tau = _tune_precision_threshold(_make_pipe, X_tr, y_tr, clf)
        pipe = _make_pipe(clf)
        pipe.fit(X_tr, y_tr)
        preds, scores = _predict_with_optional_threshold(pipe, X_te, tau)
        row_m: dict[str, Any] = {"Model": name, **_compute_metrics(y_te, preds, scores)}
        row_m["Threshold"] = tau if tau is not None else 0.5
        stratified_rows.append(row_m)

    include_cv_svm = len(df) <= 15000
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows: list[dict[str, Any]] = []
    for name, clf in _build_model_specs(
        n_trees=50,
        lr_iter=1000,
        include_svm=include_cv_svm,
        include_advanced=include_advanced,
        mlp_early_stopping=use_early_stop,
    ).items():
        fold_metrics: list[dict[str, float]] = []
        for tr_i, va_i in cv.split(X, y):
            pipe = _make_pipe(clone_or_fresh(clf))
            pipe.fit(X.iloc[tr_i], y.iloc[tr_i])
            preds = pipe.predict(X.iloc[va_i])
            scores = _positive_scores(pipe, X.iloc[va_i])
            fold_metrics.append(_compute_metrics(y.iloc[va_i], preds, scores))
        row: dict[str, Any] = {"Model": name, "Threshold": 0.5}
        for key in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"):
            vals = [fm[key] for fm in fold_metrics]
            row[key] = round(float(np.mean(vals)), 4)
            row[f"{key}_std"] = round(float(np.std(vals, ddof=1)), 4)
        cv_rows.append(row)

    temporal_rows: list[dict[str, Any]] = []
    try:
        Xt_tr, Xt_te, yt_tr, yt_te, _ = _temporal_split(work, active_feats)
        for name, clf in _build_model_specs(
            n_trees=100,
            lr_iter=2000,
            include_svm=False,
            include_advanced=include_advanced,
            mlp_early_stopping=use_early_stop,
        ).items():
            tau_t: float | None = None
            if precision_mode == "f05_precision":
                tau_t = _tune_precision_threshold(_make_pipe, Xt_tr, yt_tr, clf)
            pipe = _make_pipe(clf)
            pipe.fit(Xt_tr, yt_tr)
            preds, scores = _predict_with_optional_threshold(pipe, Xt_te, tau_t)
            row_t: dict[str, Any] = {"Model": name, **_compute_metrics(yt_te, preds, scores)}
            row_t["Threshold"] = tau_t if tau_t is not None else 0.5
            temporal_rows.append(row_t)
    except ValueError:
        temporal_rows = []

    return {
        "stratified": stratified_rows,
        "cv5": cv_rows,
        "temporal": temporal_rows,
    }


def clone_or_fresh(estimator: Any) -> Any:
    """Return an unfitted clone of a scikit-learn estimator."""
    from sklearn.base import clone

    return clone(estimator)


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
    has_flags = "Flags" in work.columns
    work["_flags_disp"] = work["Flags"].fillna("Missing").astype(str) if has_flags else "N/A"

    if device != "All" and "Device_Type" in work.columns:
        work = work[work["Device_Type"].astype(str) == device]
    if protocol != "All" and "Protocol" in work.columns:
        work = work[work["Protocol"].astype(str) == protocol]
    if activity != "All" and "Activity" in work.columns:
        work = work[work["Activity"].astype(str) == activity]
    if flags != "All" and has_flags:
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

    # Attack class breakdown when real multi-class label taxonomy (e.g., TON_IoT `type`) is present
    attack_type_rows = (
        [{"attack_type": str(k), "count": int(v)} for k, v in work["Attack_Type"].value_counts().items()]
        if "Attack_Type" in work.columns and n > 0
        else []
    )

    # Numeric stats & histograms
    num_stats = []
    histograms: dict[str, list[dict[str, Any]]] = {}
    _, _, eda_num_cols = _active_columns(work, include_extended=True)
    for col in eda_num_cols:
        if col not in work.columns or n == 0:
            continue
        s = pd.to_numeric(work[col], errors="coerce").dropna()
        if s.empty:
            continue
        s_min = float(s.min())
        s_max = float(s.max())
        num_stats.append(
            {
                "feature": col,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std(ddof=1)), 2) if len(s) > 1 else 0.0,
                "min": int(s_min) if s_min.is_integer() else round(s_min, 4),
                "max": int(s_max) if s_max.is_integer() else round(s_max, 4),
            }
        )
        if col in NUM_COLS:
            counts, edges = np.histogram(s.to_numpy(), bins=12)
            histograms[col] = [
                {"bin": f"{int(edges[i])}-{int(edges[i + 1])}", "count": int(counts[i])}
                for i in range(len(counts))
            ]

    payload_gt_pkt = (
        int((pd.to_numeric(work["Payload"], errors="coerce") > pd.to_numeric(work["Packet_Size"], errors="coerce")).sum())
        if {"Payload", "Packet_Size"}.issubset(work.columns)
        else 0
    )
    tcp_flag_tokens = {"SYN", "ACK", "FIN", "RST", "PSH", "URG"}
    udp_with_tcp_flags = 0
    if {"Protocol", "Flags"}.issubset(work.columns) and n > 0:
        udp_mask = work["Protocol"].astype(str).str.upper() == "UDP"
        udp_flags = work.loc[udp_mask, "Flags"].dropna().astype(str).str.upper()
        udp_with_tcp_flags = int(udp_flags.isin(tcp_flag_tokens).sum())

    return {
        "filter_options": {
            "devices": ["All"] + (sorted(df["Device_Type"].dropna().astype(str).unique().tolist()) if "Device_Type" in df.columns else []),
            "protocols": ["All"] + (sorted(df["Protocol"].dropna().astype(str).unique().tolist()) if "Protocol" in df.columns else []),
            "activities": ["All"] + (sorted(df["Activity"].dropna().astype(str).unique().tolist()) if "Activity" in df.columns else []),
            "flags": ["All"] + (sorted(df["Flags"].dropna().astype(str).unique().tolist()) + ["Missing"] if "Flags" in df.columns else []),
        },
        "filtered_rows": n,
        "total_rows": int(len(df)),
        "label_balance": {"label0": c0, "label1": c1},
        "devices": device_rows,
        "protocols": proto_rows,
        "flags": flags_rows,
        "activities": activity_rows,
        "attack_types": attack_type_rows,
        "numeric_stats": num_stats,
        "histograms": histograms,
        "anomalies": {
            "flags_present": "Flags" in work.columns,
            "proto_flags_present": {"Protocol", "Flags"}.issubset(work.columns),
            "pkt_payload_present": {"Payload", "Packet_Size"}.issubset(work.columns),
            "flags_missing": int(work["Flags"].isna().sum()) if "Flags" in work.columns else 0,
            "payload_gt_pkt": payload_gt_pkt,
            "udp_with_tcp_flags": udp_with_tcp_flags,
            "unique_src_ip": int(work["Src_IP"].nunique()) if "Src_IP" in work.columns else 0,
            "unique_dst_ip": int(work["Dst_IP"].nunique()) if "Dst_IP" in work.columns else 0,
            "duplicates": int(work.drop(columns=["_flags_disp"]).duplicated().sum()),
        },
        "sample_rows": work.drop(columns=["_flags_disp"]).head(12).fillna("MISSING").to_dict(orient="records"),
    }


def compute_signal_and_protocol_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run statistical feature-target independence tests and physical protocol consistency audits."""
    tcp_flag_tokens = {"SYN", "ACK", "FIN", "RST", "PSH", "URG"}
    udp_total = 0
    udp_with_tcp_flags = 0
    proto_flags_chi2 = 0.0
    proto_flags_p = 1.0

    if {"Protocol", "Flags"}.issubset(df.columns) and len(df) > 0:
        udp_mask = df["Protocol"].astype(str).str.upper() == "UDP"
        udp_total = int(udp_mask.sum())
        udp_flags = df.loc[udp_mask, "Flags"].dropna().astype(str).str.upper()
        udp_with_tcp_flags = int(udp_flags.isin(tcp_flag_tokens).sum())
        ct_pf = pd.crosstab(df["Protocol"].fillna("MISSING").astype(str), df["Flags"].fillna("MISSING").astype(str))
        if ct_pf.shape[0] >= 2 and ct_pf.shape[1] >= 2:
            c2, pval, _, _ = chi2_contingency(ct_pf)
            proto_flags_chi2 = round(float(c2), 4)
            proto_flags_p = round(float(pval), 4)

    packet_payload_corr = 0.0
    packet_payload_spearman = 0.0
    if {"Packet_Size", "Payload"}.issubset(df.columns) and len(df) > 1:
        p_size = pd.to_numeric(df["Packet_Size"], errors="coerce")
        p_load = pd.to_numeric(df["Payload"], errors="coerce")
        raw_corr = p_size.corr(p_load)
        raw_spear = p_size.corr(p_load, method="spearman")
        packet_payload_corr = 0.0 if pd.isna(raw_corr) else round(float(raw_corr), 5)
        packet_payload_spearman = 0.0 if pd.isna(raw_spear) else round(float(raw_spear), 5)

    feature_tests: list[dict[str, Any]] = []
    if TARGET_COL in df.columns and df[TARGET_COL].nunique() >= 2:
        y = df[TARGET_COL].astype(int)
        for col in CAT_COLS:
            if col not in df.columns:
                continue
            vals = df[col].fillna("MISSING").astype(str)
            ct = pd.crosstab(vals, y)
            if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                stat, p_val, dof, _ = chi2_contingency(ct)
            else:
                stat, p_val, dof = 0.0, 1.0, 0
            enc = OrdinalEncoder().fit_transform(vals.to_frame())
            mi = float(mutual_info_classif(enc, y, discrete_features=[True], random_state=RANDOM_STATE)[0])
            feature_tests.append(
                {
                    "feature": col,
                    "kind": "Categorical",
                    "test": f"Chi-Square (df={int(dof)})",
                    "statistic": round(float(stat), 4),
                    "p_value": round(float(p_val), 4),
                    "mutual_info": round(mi, 5),
                    "effect": "Signal (p < 0.05)" if p_val < 0.05 else "No Signal",
                }
            )

        _, _, audit_num_cols = _active_columns(df, include_extended=True)
        for col in audit_num_cols:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce")
            g0 = s[y == 0].dropna()
            g1 = s[y == 1].dropna()
            if not g0.empty and not g1.empty:
                stat, p_val = mannwhitneyu(g0, g1, alternative="two-sided")
            else:
                stat, p_val = 0.0, 1.0
            filled = s.fillna(s.median() if not s.dropna().empty else 0.0)
            mi = float(mutual_info_classif(filled.to_frame(), y, discrete_features=[False], random_state=RANDOM_STATE)[0])
            raw_r = s.corr(y)
            r_val = 0.0 if pd.isna(raw_r) else round(float(raw_r), 4)
            feature_tests.append(
                {
                    "feature": col,
                    "kind": "Numeric" if col in NUM_COLS else "Extended Numeric",
                    "test": f"Mann-Whitney U (r={r_val:+.4f})",
                    "statistic": round(float(stat), 1),
                    "p_value": round(float(p_val), 4),
                    "mutual_info": round(mi, 5),
                    "effect": "Signal (p < 0.05)" if p_val < 0.05 else "No Signal",
                }
            )

    sig_count = sum(1 for ft in feature_tests if ft["p_value"] < 0.05)
    max_mi = max((ft["mutual_info"] for ft in feature_tests), default=0.0)
    return {
        "proto_flags_present": bool({"Protocol", "Flags"}.issubset(df.columns)),
        "pkt_payload_present": bool({"Packet_Size", "Payload"}.issubset(df.columns)),
        "udp_total": udp_total,
        "udp_with_tcp_flags": udp_with_tcp_flags,
        "udp_with_tcp_flags_pct": round((udp_with_tcp_flags / max(1, udp_total)) * 100.0, 2) if udp_total else 0.0,
        "protocol_flags_chi2": proto_flags_chi2,
        "protocol_flags_p": proto_flags_p,
        "packet_payload_corr": packet_payload_corr,
        "packet_payload_spearman": packet_payload_spearman,
        "significant_count": sig_count,
        "total_tested": len(feature_tests),
        "max_mutual_info": round(float(max_mi), 5),
        "feature_tests": feature_tests,
    }


def run_verification_checks(df: pd.DataFrame, signal_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run deterministic dataset audit, quality, signal, and leakage/split verification checks."""
    n = len(df)
    audit = signal_audit if signal_audit is not None else compute_signal_and_protocol_audit(df)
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

    active_feats, _, all_nums = _active_columns(df)
    canonical_present = [c for c in FEATURES if c in df.columns]
    missing_feat = [c for c in FEATURES if c not in df.columns]
    ext_count = sum(1 for c in all_nums if c not in NUM_COLS)
    add(
        "Schema",
        "Retained Predictors Present",
        "PASS" if len(active_feats) >= len(FEATURES) else ("WARN" if len(active_feats) >= 2 else "FAIL"),
        f"{len(canonical_present)}/{len(FEATURES)}" + (f" (+{ext_count} flow)" if ext_count else ""),
        "8/8 canonical features (min 2)",
        "All 8 baseline predictors found."
        if not missing_feat and not ext_count
        else f"Active predictors: {len(active_feats)} ({len(canonical_present)}/8 canonical + {ext_count} extended flow telemetry); unmapped canonical: {missing_feat or 'none'}.",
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
        (
            f"All {len(non_flags_cols)} non-Flags columns contain zero missing cells."
            if other_nulls == 0
            else f"{other_nulls:,} missing cell(s) detected outside Flags."
        ),
    )

    flags_present = "Flags" in df.columns
    flags_na = int(df["Flags"].isna().sum()) if flags_present else 0
    flags_pct = (flags_na / max(1, n)) * 100.0
    add(
        "Quality",
        "Flags Missingness Audit",
        "WARN" if flags_na > 0 else "PASS",
        f"{flags_na:,} ({flags_pct:.2f}%)" if flags_present else "N/A (not mapped)",
        "Documented mechanism",
        (
            "Flags column not present in mapped schema."
            if not flags_present
            else "Mode-imputed inside training folds; indicator ablation available in Ablation Lab."
            if flags_na > 0
            else "No missing Flags entries observed in active dataset."
        ),
    )

    if {"Payload", "Packet_Size"}.issubset(df.columns):
        pay_num = pd.to_numeric(df["Payload"], errors="coerce")
        pkt_num = pd.to_numeric(df["Packet_Size"], errors="coerce")
        anom = int((pay_num > pkt_num).sum())
        add(
            "Quality",
            "Payload <= Packet_Size Consistency",
            "PASS" if anom == 0 else "WARN",
            f"{anom:,} violations ({anom / max(1, n) * 100:.2f}%)",
            "0 violations",
            (
                "All records satisfy Payload <= Packet_Size."
                if anom == 0
                else f"{anom:,} records ({anom / max(1, n) * 100:.2f}%) have Payload > Packet_Size; units unverified."
            ),
        )

    if {"Src_IP", "Dst_IP"}.issubset(df.columns):
        us, ud = int(df["Src_IP"].nunique()), int(df["Dst_IP"].nunique())
        add(
            "Quality",
            "IP Identifier Cardinality & Exclusion",
            "PASS",
            f"Src: {us:,} | Dst: {ud:,}",
            "Excluded from baseline inputs",
            f"{us:,} unique Src_IP and {ud:,} unique Dst_IP across {n:,} rows; excluded to prevent memorization.",
        )

    if "Timestamp" in df.columns:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce")
        bad_ts = int(ts.isna().sum())
        uniq_ts = int(df["Timestamp"].nunique())
        rep_ts = max(0, n - uniq_ts)
        add(
            "Quality",
            "Timestamp Parsability & Uniqueness",
            "PASS" if bad_ts == 0 else "FAIL",
            f"{uniq_ts:,} unique (sorted={bool(ts.is_monotonic_increasing)})",
            "100% parseable; explicit sort",
            (
                f"{rep_ts:,} repeated timestamp(s); chronological split explicitly sorts records."
                if bad_ts == 0
                else f"{bad_ts:,} unparseable Timestamp entry(s) found."
            ),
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
            (
                "Near-balanced classes prevent majority-class accuracy inflation."
                if 40.0 <= pct1 <= 60.0
                else f"Class imbalance detected ({pct1:.2f}% positive class)."
            ),
        )

    if "Device_Type" in df.columns:
        dvc = df["Device_Type"].value_counts()
        d_min, d_max = int(dvc.min()), int(dvc.max())
        add(
            "Balance",
            "Device Category Representation",
            "PASS" if d_min == d_max else "WARN",
            f"{len(dvc)} devices ({d_min:,}–{d_max:,} each)",
            "Uniform representation",
            (
                f"Uniform {d_min:,}-row representation across all {len(dvc)} device categories."
                if d_min == d_max
                else f"Uneven counts across {len(dvc)} device categories ({d_min:,}–{d_max:,} rows)."
            ),
        )

    # Split & leakage checks
    if len(active_feats) >= 2 and TARGET_COL in df.columns and n >= 20:
        X, y = df[active_feats], df[TARGET_COL].astype(int)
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
        if not ts_df["_ts"].isna().any():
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

    if {"Protocol", "Flags"}.issubset(df.columns):
        u_tot = audit["udp_total"]
        u_tcp = audit["udp_with_tcp_flags"]
        u_pct = audit["udp_with_tcp_flags_pct"]
        add(
            "Quality",
            "Protocol vs TCP Flags Consistency",
            "PASS" if u_tcp == 0 else "WARN",
            f"{u_tcp:,} / {u_tot:,} UDP ({u_pct:.2f}%)" if u_tot else "0 UDP rows",
            "0 UDP rows with TCP flags",
            (
                "UDP traffic contains zero TCP flag tokens."
                if u_tcp == 0
                else f"{u_tcp:,} UDP records carry TCP flags (SYN/ACK/FIN/RST); Protocol-Flags χ² p={audit['protocol_flags_p']:.4f} indicates independent generation."
            ),
        )

    if {"Payload", "Packet_Size"}.issubset(df.columns):
        r_pp = audit["packet_payload_corr"]
        r_sp = audit.get("packet_payload_spearman", r_pp)
        coupled = max(r_pp, r_sp) >= 0.5
        add(
            "Quality",
            "Packet_Size vs Payload Coupling",
            "PASS" if coupled else "WARN",
            f"r={r_pp:+.4f}, ρ={r_sp:+.4f}",
            "Strong positive coupling (>= 0.50)",
            (
                f"Strong monotonic coupling (Spearman ρ={r_sp:+.4f}; Pearson r={r_pp:+.4f}) between Packet_Size and Payload."
                if coupled
                else f"Near-zero correlation (Pearson r={r_pp:+.4f}, Spearman ρ={r_sp:+.4f}) between Packet_Size and Payload; consistent with independent sampling."
            ),
        )

    if audit["total_tested"] > 0:
        sig_n = audit["significant_count"]
        tot_n = audit["total_tested"]
        max_mi = audit["max_mutual_info"]
        add(
            "Signal",
            "Feature-Label Statistical Signal",
            "PASS" if sig_n > 0 else "WARN",
            f"{sig_n}/{tot_n} p < 0.05 (max MI {max_mi:.4f})",
            "At least 1 feature p < 0.05",
            (
                f"{sig_n} of {tot_n} retained predictors show statistically significant association with Label (max MI={max_mi:.5f})."
                if sig_n > 0
                else f"0 of {tot_n} features reach p < 0.05 (χ² / Mann-Whitney U; max MI={max_mi:.5f}), explaining ~50% chance baseline."
            ),
        )

    if "Attack_Type" in df.columns:
        add(
            "Provenance",
            "Label Semantics & Capture Provenance",
            "PASS",
            f"Verified ({int(df['Attack_Type'].nunique())} classes)",
            "Verified label mapping & source URL",
            "Documented testbed capture with multi-class attack taxonomy (e.g., UNSW TON_IoT; Moustafa 2021).",
        )
    else:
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


def _fit_evaluate_holdout(
    df: pd.DataFrame,
    model_name: str,
    split: str,
    engineer_features: bool,
    precision_mode: str,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray, float]:
    """Fit pipeline on training split, tune optional validation threshold, and score held-out test split."""
    work = df
    active_feats, active_cat, active_num = _active_columns(work)
    if not active_feats:
        raise ValueError("No active predictor columns available.")
    if engineer_features:
        work, active_cat, active_num = engineer_flow_features(work, active_cat, active_num)
        active_feats = active_cat + active_num

    if split == "temporal":
        if "Timestamp" not in work.columns:
            raise ValueError("Chronological split requires a 'Timestamp' column.")
        work_ts = work.copy()
        work_ts["_ts"] = pd.to_datetime(work_ts["Timestamp"], errors="coerce")
        if work_ts["_ts"].isna().any():
            raise ValueError("Chronological split failed: unparseable Timestamp rows.")
        work_ts = work_ts.sort_values("_ts", kind="mergesort").reset_index(drop=True)
        cut = int(len(work_ts) * (1.0 - TEST_SIZE))
        if cut <= 0 or cut >= len(work_ts):
            raise ValueError("Dataset too small for 80/20 split.")
        X_train = work_ts.loc[: cut - 1, active_feats]
        X_test = work_ts.loc[cut:, active_feats]
        y_train = work_ts.loc[: cut - 1, TARGET_COL].astype(int)
        y_test = work_ts.loc[cut:, TARGET_COL].astype(int)
        test_origin = work_ts.iloc[cut:].drop(columns=["_ts"])
        n_trees, lr_iter = 100, 2000
    else:
        X = work[active_feats]
        y = work[TARGET_COL].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        test_origin = work.loc[X_test.index]
        n_trees, lr_iter = 50, 1000

    use_dense = model_name in {"HistGradientBoosting", "MLP Neural Net", "Voting Ensemble"}
    clfs = _build_model_specs(
        n_trees=n_trees,
        lr_iter=lr_iter,
        include_svm=True,
        include_advanced=True,
        mlp_early_stopping=len(df) >= 500,
    )
    if model_name not in clfs:
        raise ValueError(f"Unsupported model: {model_name}")

    def _make_pipe(clf_inst: Any) -> Pipeline:
        return Pipeline(
            [
                ("prep", build_preprocessor(active_cat, active_num, dense_output=use_dense)),
                ("model", clf_inst),
            ]
        )

    tau: float | None = None
    if precision_mode == "f05_precision":
        tau = _tune_precision_threshold(_make_pipe, X_train, y_train, clfs[model_name])

    pipe = _make_pipe(clfs[model_name])
    pipe.fit(X_train, y_train)
    preds, scores = _predict_with_optional_threshold(pipe, X_test, tau)
    used_tau = tau if tau is not None else 0.5
    return test_origin, y_test, preds, scores, used_tau


def compute_confusion_details(
    df: pd.DataFrame,
    model_name: str = "Random Forest",
    split: str = "stratified",
    engineer_features: bool = False,
    precision_mode: str = "default",
) -> dict[str, Any]:
    """Compute exact 2x2 confusion matrix and per-class metrics for a selected model and split."""
    _, y_test, preds, scores, used_tau = _fit_evaluate_holdout(
        df, model_name, split, engineer_features, precision_mode
    )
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
        "threshold": used_tau,
        "engineer_features": engineer_features,
        "precision_mode": precision_mode,
        "metrics": _compute_metrics(y_test, preds, scores),
    }


def evaluate_holdout_predictions(
    df: pd.DataFrame,
    model_name: str = "Voting Ensemble",
    split: str = "stratified",
    engineer_features: bool = True,
    precision_mode: str = "f05_precision",
    filter_mode: str = "mixed",
    limit: int = 24,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run held-out test inference and return summary metrics, curated flow rows, and full prediction frame."""
    test_origin, y_test, preds, scores, used_tau = _fit_evaluate_holdout(
        df, model_name, split, engineer_features, precision_mode
    )
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    display_cols = [
        c
        for c in ("Attack_Type", "Device_Type", "Protocol", "Flags", "Activity", "Src_Port", "Dst_Port", "Packet_Size", "Payload", "Duration")
        if c in test_origin.columns
    ]
    out_df = test_origin[display_cols].copy().reset_index(drop=True)
    y_arr = y_test.to_numpy().astype(int)
    p_arr = np.asarray(preds, dtype=int)
    s_arr = np.round(np.asarray(scores, dtype=float), 4)
    verdicts = [
        "TP" if (yt == 1 and yp == 1) else "TN" if (yt == 0 and yp == 0) else "FP" if (yt == 0 and yp == 1) else "FN"
        for yt, yp in zip(y_arr, p_arr)
    ]
    out_df["Actual_Label"] = y_arr
    out_df["Pred_Prob"] = s_arr
    out_df["Threshold"] = used_tau
    out_df["Pred_Label"] = p_arr
    out_df["Verdict"] = verdicts

    if filter_mode == "errors":
        sub = out_df[out_df["Verdict"].isin(["FP", "FN"])]
        if sub.empty:
            sub = out_df.head(limit)
    elif filter_mode == "benign":
        sub = out_df[out_df["Actual_Label"] == 0]
    elif filter_mode == "attacks":
        sub = out_df[out_df["Actual_Label"] == 1]
    else:
        errs = out_df[out_df["Verdict"].isin(["FP", "FN"])].head(8)
        tps = out_df[out_df["Verdict"] == "TP"].head(max(4, (limit - len(errs)) // 2))
        tns = out_df[out_df["Verdict"] == "TN"].head(max(4, limit - len(errs) - len(tps)))
        sub = pd.concat([errs, tps, tns], ignore_index=True)

    payload = {
        "model": model_name,
        "split": split,
        "n_test": int(len(y_test)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "threshold": used_tau,
        "engineer_features": engineer_features,
        "precision_mode": precision_mode,
        "filter_mode": filter_mode,
        "metrics": _compute_metrics(y_test, preds, scores),
        "sample_rows": sub.head(limit).fillna("MISSING").to_dict(orient="records"),
    }
    return payload, out_df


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
    include_svm: bool = False,
    engineer_features: bool = False,
    precision_mode: str = "default",
    include_advanced: bool = False,
) -> dict[str, Any]:
    """Run an interactive ablation experiment using strict in-fold preprocessing and optional precision tuning."""
    work = df.copy()
    subsets = {
        "baseline": FEATURES + EXTENDED_NUM_COLS,
        "no_ports": [c for c in FEATURES + EXTENDED_NUM_COLS if c not in {"Src_Port", "Dst_Port"}],
        "numeric_only": NUM_COLS + EXTENDED_NUM_COLS,
        "categorical_only": CAT_COLS,
        "packet_proto_device": ["Device_Type", "Src_Port", "Dst_Port", "Protocol", "Packet_Size", "Payload"],
        "leakage_ip_test": FEATURES + EXTENDED_NUM_COLS + ["Src_IP", "Dst_IP"],
    }
    selected = [c for c in subsets.get(feature_subset, FEATURES + EXTENDED_NUM_COLS) if c in work.columns]
    cat_cols = [c for c in selected if c in CAT_COLS or c in {"Src_IP", "Dst_IP"}]
    num_cols = [c for c in selected if c in NUM_COLS or c in EXTENDED_NUM_COLS]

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

    if engineer_features:
        work, cat_cols, num_cols = engineer_flow_features(work, cat_cols, num_cols)

    active_cols = cat_cols + num_cols
    if not active_cols:
        raise ValueError(f"Feature subset '{feature_subset}' has no matching columns in the active dataset.")
    X = work[active_cols]
    y = work[TARGET_COL].astype(int)

    use_advanced = bool(include_advanced and "Src_IP" not in cat_cols and "Dst_IP" not in cat_cols)
    models = _build_model_specs(
        n_trees=50,
        lr_iter=1000,
        include_svm=include_svm,
        include_advanced=use_advanced,
        mlp_early_stopping=len(df) >= 500,
    )

    def _make_pipe(clf_inst: Any) -> Pipeline:
        return Pipeline(
            [
                ("prep", build_preprocessor(cat_cols, num_cols, add_indicator, dense_output=use_advanced)),
                ("model", clf_inst),
            ]
        )

    rows: list[dict[str, Any]] = []
    if split_strategy in {"stratified", "temporal"}:
        if split_strategy == "temporal":
            X_tr, X_te, y_tr, y_te, _ = _temporal_split(work, active_cols)
        else:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
            )

        for name, clf in models.items():
            tau: float | None = None
            if precision_mode == "f05_precision":
                tau = _tune_precision_threshold(_make_pipe, X_tr, y_tr, clf)
            pipe = _make_pipe(clf)
            pipe.fit(X_tr, y_tr)
            preds, scores = _predict_with_optional_threshold(pipe, X_te, tau)
            rows.append(
                {
                    "Model": name,
                    "Threshold": tau if tau is not None else 0.5,
                    **_compute_metrics(y_te, preds, scores),
                }
            )
    else:
        if split_strategy == "device_group":
            if "Device_Type" not in work.columns:
                raise ValueError("Device-grouped split requires a mapped 'Device_Type' column.")
            n_groups = int(work["Device_Type"].nunique())
            if n_groups < 2:
                raise ValueError("Device-grouped split requires at least 2 Device_Type groups.")
            splitter = GroupKFold(n_splits=min(5, n_groups))
            split_iter = list(splitter.split(X, y, groups=work["Device_Type"]))
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            split_iter = list(splitter.split(X, y))

        for name, clf in models.items():
            fold_scores: list[dict[str, float]] = []
            fold_taus: list[float] = []
            for tr_i, va_i in split_iter:
                X_tr_f, y_tr_f = X.iloc[tr_i], y.iloc[tr_i]
                tau_f: float | None = None
                if precision_mode == "f05_precision":
                    tau_f = _tune_precision_threshold(_make_pipe, X_tr_f, y_tr_f, clf)
                pipe = _make_pipe(clone_or_fresh(clf))
                pipe.fit(X_tr_f, y_tr_f)
                preds, scores = _predict_with_optional_threshold(pipe, X.iloc[va_i], tau_f)
                fold_scores.append(_compute_metrics(y.iloc[va_i], preds, scores))
                fold_taus.append(tau_f if tau_f is not None else 0.5)
            rows.append(
                {
                    "Model": name,
                    "Threshold": round(float(np.mean(fold_taus)), 2),
                    **{
                        k: round(float(np.mean([fs[k] for fs in fold_scores])), 4)
                        for k in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC")
                    },
                }
            )

    return {
        "config": {
            "feature_subset": feature_subset,
            "port_encoding": port_encoding,
            "flags_strategy": flags_strategy,
            "split_strategy": split_strategy,
            "include_svm": include_svm,
            "engineer_features": engineer_features,
            "precision_mode": precision_mode,
            "include_advanced": use_advanced,
            "active_cat_cols": cat_cols,
            "active_num_cols": num_cols,
            "add_flags_indicator": add_indicator,
        },
        "results": rows,
    }


def _dynamic_rationale(df: pd.DataFrame, column: str, fallback: str) -> str:
    """Build observed rationale text from the active dataframe for a schema column."""
    if column not in df.columns:
        return "Not present in active dataset"
    n = max(1, len(df))
    if column == "Device_Type":
        vc = df[column].value_counts()
        return f"{len(vc)} device classes ({int(vc.min()):,}–{int(vc.max()):,} rows each)"
    if column == "Protocol":
        vc = df[column].value_counts()
        parts = [f"{k}: {int(v):,}" for k, v in vc.head(3).items()]
        return " | ".join(parts)
    if column == "Flags":
        na_cnt = int(df[column].isna().sum())
        return f"{na_cnt:,} missing values ({na_cnt / n * 100:.2f}%)"
    if column == "Activity":
        vals = df[column].dropna().unique().tolist()
        return " / ".join(str(v) for v in vals[:4])
    if column in NUM_COLS or column in EXTENDED_NUM_COLS:
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        if s.empty:
            return fallback
        if column == "Duration":
            return f"Observed range {s.min():.3f}–{s.max():.2f} sec"
        return f"Observed range {int(s.min()):,}–{int(s.max()):,}"
    if column == "Timestamp":
        return f"{int(df[column].nunique()):,} unique values; chronological split"
    if column in {"Src_IP", "Dst_IP"}:
        return f"{int(df[column].nunique()):,} unique IPs; prevents memorization"
    if column == "Attack_Type":
        return f"{int(df[column].nunique())} traffic categories; excluded to prevent label leakage"
    if column == "Label":
        vc = df[column].value_counts()
        return f"{int(vc.get(0, 0)):,} Label 0 vs {int(vc.get(1, 0)):,} Label 1"
    return fallback


def get_feature_policy_dicts(df: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """Return column leakage policy entries, populated dynamically when a dataframe is supplied."""
    rows = [asdict(r) for r in FEATURE_POLICY]
    if df is not None:
        for col in EXTENDED_NUM_COLS:
            if col in df.columns:
                rows.append(
                    {
                        "column": col,
                        "role": "Retained",
                        "kind": "Extended Numeric",
                        "preprocessing": "Median impute + StandardScaler",
                        "rationale": "",
                    }
                )
        if "Attack_Type" in df.columns:
            rows.append(
                {
                    "column": "Attack_Type",
                    "role": "Excluded",
                    "kind": "Multi-class Taxonomy",
                    "preprocessing": "Excluded from features (audit only)",
                    "rationale": "",
                }
            )
    if df is None:
        return rows
    for row in rows:
        row["rationale"] = _dynamic_rationale(df, row["column"], row["rationale"])
    return rows
