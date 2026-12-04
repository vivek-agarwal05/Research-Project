"""FastAPI server for the Smart-Home IoT Traffic Research Presentation & Audit Workbench."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analysis_engine import (
    ALL_CANONICAL_COLS,
    FEATURES,
    TARGET_COL,
    _active_columns,
    apply_column_mapping,
    compute_all_split_results,
    compute_confusion_details,
    compute_dataset_meta,
    compute_eda_payload,
    compute_signal_and_protocol_audit,
    get_feature_policy_dicts,
    load_default_datasets,
    run_ablation,
    run_verification_checks,
    suggest_column_mapping,
)
from research_content import (
    FINDINGS_AND_LIMITATIONS,
    METHODOLOGY_CATALOG,
    PAPER_META,
    PROBLEM_GAP,
    PROVENANCE_DIFF,
    REFERENCES,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

app = FastAPI(
    title="Smart-Home IoT Traffic Research Console",
    description="Interactive research presentation and dataset verification workbench.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_DEFAULT_DF, _DEFAULT_RESULTS = load_default_datasets()


def _default_audit_log() -> list[dict[str, str]]:
    return [
        {"ts": "INIT", "level": "INFO", "source": "dataset_loader", "msg": f"Loaded default iot_traffic_data.csv ({len(_DEFAULT_DF):,} × {_DEFAULT_DF.shape[1]})"},
        {"ts": "INIT", "level": "INFO", "source": "results_loader", "msg": "Loaded baseline_model_results.csv, 5fold_cv_results.csv, temporal_holdout_results.csv"},
        {"ts": "INIT", "level": "WARN", "source": "signal_audit", "msg": "0/8 retained features reach p < 0.05 (max MI 0.0055); explains ~0.50 chance baseline"},
        {"ts": "INIT", "level": "WARN", "source": "physical_audit", "msg": "Detected 3,972/4,968 UDP rows with TCP flags and 4,553 rows with Payload > Packet_Size"},
        {"ts": "INIT", "level": "WARN", "source": "provenance_gate", "msg": "Label (0/1) semantics & capture provenance unverified [Information Required]"},
    ]


def _build_custom_provenance_diff(
    df: pd.DataFrame, eda: dict[str, Any], meta: dict[str, Any]
) -> list[dict[str, Any]]:
    n = max(1, len(df))
    c0, c1 = eda["label_balance"]["label0"], eda["label_balance"]["label1"]
    flags_na = eda["anomalies"]["flags_missing"]
    pay_gt = eda["anomalies"]["payload_gt_pkt"]
    dups = eda["anomalies"]["duplicates"]
    return [
        {"line": 1, "kind": "ctx", "text": f"Dataset: {meta['name']} ({len(df):,} rows × {df.shape[1]} cols)"},
        {"line": 2, "kind": "add", "text": f"+ Audited: {dups:,} duplicate rows; {meta['device_count']} device classes"},
        {"line": 3, "kind": "add", "text": f"+ Audited: {c0:,} Label (0) vs {c1:,} Label (1)"},
        {"line": 4, "kind": "add", "text": "+ Enforced: IP & Timestamp excluded from baseline features"},
        {"line": 5, "kind": "del", "text": f"- Flags missing: {flags_na:,} ({flags_na / n * 100:.2f}%) | Payload > Pkt: {pay_gt:,} ({pay_gt / n * 100:.2f}%)"},
        {"line": 6, "kind": "del", "text": "- [Information Required]: Confirm label mapping & provenance for uploaded CSV"},
    ]


_ACTIVE_STATE: dict[str, Any] = {
    "df": _DEFAULT_DF,
    "dataset_name": "iot_traffic_data.csv (workspace default)",
    "is_custom": False,
    "results": _DEFAULT_RESULTS,
    "audit_log": _default_audit_log(),
}


class AblationRequest(BaseModel):
    feature_subset: str = "baseline"
    port_encoding: str = "numeric"
    flags_strategy: str = "mode"
    split_strategy: str = "stratified"
    include_svm: bool = False


async def _parse_uploaded_csv(file: UploadFile) -> tuple[pd.DataFrame, str]:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 50 MB size limit.")
    filename = file.filename or "uploaded.csv"
    try:
        compression = "gzip" if filename.endswith(".gz") else None
        df = pd.read_csv(io.BytesIO(raw), compression=compression)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc
    return df, filename


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/bootstrap")
def get_bootstrap() -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    is_custom: bool = _ACTIVE_STATE["is_custom"]
    signal_audit = compute_signal_and_protocol_audit(df)
    verification = run_verification_checks(df, signal_audit=signal_audit)
    eda = compute_eda_payload(df)
    rf_cm = get_confusion_matrix(model="Random Forest", split="stratified")
    meta = compute_dataset_meta(df, _ACTIVE_STATE["dataset_name"], is_custom)
    provenance_diff = _build_custom_provenance_diff(df, eda, meta) if is_custom else PROVENANCE_DIFF

    return {
        "paper": PAPER_META,
        "provenance_diff": provenance_diff,
        "problem_gap": PROBLEM_GAP,
        "methodology": METHODOLOGY_CATALOG,
        "feature_policy": get_feature_policy_dicts(df),
        "findings_limitations": FINDINGS_AND_LIMITATIONS,
        "references": REFERENCES,
        "dataset_meta": meta,
        "eda": eda,
        "signal_audit": signal_audit,
        "verification": verification,
        "results": _ACTIVE_STATE["results"],
        "confusion_matrix": rf_cm,
        "audit_log": _ACTIVE_STATE["audit_log"],
    }


@app.get("/api/eda")
def get_filtered_eda(
    device: Annotated[str, Query()] = "All",
    protocol: Annotated[str, Query()] = "All",
    activity: Annotated[str, Query()] = "All",
    flags: Annotated[str, Query()] = "All",
) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    return compute_eda_payload(df, device=device, protocol=protocol, activity=activity, flags=flags)


@app.get("/api/confusion-matrix")
def get_confusion_matrix(
    model: Annotated[str, Query()] = "Random Forest",
    split: Annotated[str, Query()] = "stratified",
) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    if not _ACTIVE_STATE["is_custom"] and model == "Random Forest" and split == "stratified":
        return {
            "model": "Random Forest",
            "split": "stratified",
            "n_test": 2000,
            "tn": 584,
            "fp": 439,
            "fn": 552,
            "tp": 425,
            "source": "Documented Paper Audit (baseline_model_results.csv)",
        }
    try:
        cm = compute_confusion_details(df, model_name=model, split=split)
        cm["source"] = "Live scikit-learn recomputation"
        return cm
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ablation")
def post_ablation(req: AblationRequest) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    try:
        res = run_ablation(
            df,
            feature_subset=req.feature_subset,
            port_encoding=req.port_encoding,
            flags_strategy=req.flags_strategy,
            split_strategy=req.split_strategy,
            include_svm=req.include_svm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    top_row = max(res["results"], key=lambda r: r["ROC_AUC"])
    _ACTIVE_STATE["audit_log"].insert(
        0,
        {
            "ts": "ABLATION",
            "level": "INFO",
            "source": "ablation_lab",
            "msg": f"{req.feature_subset} | {req.port_encoding} | {req.flags_strategy} -> Top ROC-AUC {top_row['ROC_AUC']:.4f} ({top_row['Model']})",
        },
    )
    return {**res, "audit_log": _ACTIVE_STATE["audit_log"][:25]}


@app.post("/api/preview-columns")
async def preview_columns(file: UploadFile = File(...)) -> dict[str, Any]:
    df, filename = await _parse_uploaded_csv(file)
    cols = df.columns.tolist()
    suggested = suggest_column_mapping(cols)

    exact_cols = all(c in cols for c in FEATURES + [TARGET_COL])
    exact_binary = False
    if exact_cols:
        lbl = pd.to_numeric(df[TARGET_COL], errors="coerce")
        exact_binary = bool(not lbl.isna().any() and set(lbl.unique()).issubset({0, 1}))

    target_candidates: dict[str, list[str]] = {}
    for c in cols:
        nuniq = int(df[c].nunique(dropna=True))
        if 2 <= nuniq <= 25:
            target_candidates[c] = [str(v) for v in df[c].dropna().unique().tolist()[:20]]

    return {
        "filename": filename,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": cols,
        "canonical_fields": ALL_CANONICAL_COLS,
        "suggested_mapping": suggested,
        "exact_schema_ready": bool(exact_cols and exact_binary),
        "target_candidates": target_candidates,
    }


@app.post("/api/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    mapping_json: str | None = Form(None),
    benign_value: str | None = Form(None),
) -> dict[str, Any]:
    df, filename = await _parse_uploaded_csv(file)

    if mapping_json:
        try:
            mapping = json.loads(mapping_json)
            if not isinstance(mapping, dict):
                raise ValueError("Column mapping must be a JSON object.")
            df = apply_column_mapping(df, mapping, benign_value=benign_value)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        missing = [c for c in FEATURES + [TARGET_COL] if c not in df.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded dataset is missing required columns: {missing}",
            )

    active_feats, _, _ = _active_columns(df)
    if len(active_feats) < 2:
        raise HTTPException(status_code=400, detail="At least 2 feature columns must be present/mapped.")

    if len(df) < 25:
        raise HTTPException(status_code=400, detail="Uploaded dataset must contain at least 25 rows.")

    lbl = pd.to_numeric(df[TARGET_COL], errors="coerce")
    if lbl.isna().any() or not set(lbl.unique()).issubset({0, 1}):
        raise HTTPException(status_code=400, detail="Target column 'Label' must contain strictly binary 0/1 values with no nulls.")
    if len(lbl.unique()) < 2 or int(lbl.value_counts().min()) < 5:
        raise HTTPException(status_code=400, detail="Each binary class (0 and 1) must have at least 5 rows for 5-fold CV.")

    df[TARGET_COL] = lbl.astype(int)
    try:
        new_results = compute_all_split_results(df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to evaluate uploaded dataset: {exc}") from exc

    flags_na = int(df["Flags"].isna().sum()) if "Flags" in df.columns else 0
    pay_gt = (
        int((pd.to_numeric(df["Payload"], errors="coerce") > pd.to_numeric(df["Packet_Size"], errors="coerce")).sum())
        if {"Payload", "Packet_Size"}.issubset(df.columns)
        else 0
    )
    sig_audit = compute_signal_and_protocol_audit(df)
    top_strat = max(new_results["stratified"], key=lambda r: r["ROC_AUC"])

    _ACTIVE_STATE["df"] = df
    _ACTIVE_STATE["dataset_name"] = filename
    _ACTIVE_STATE["is_custom"] = True
    _ACTIVE_STATE["results"] = new_results
    _ACTIVE_STATE["audit_log"] = [
        {"ts": "UPLOAD", "level": "INFO", "source": "dataset_loader", "msg": f"Loaded custom dataset {filename} ({len(df):,} × {df.shape[1]}, {len(active_feats)}/8 features)"},
        {"ts": "EVAL", "level": "INFO", "source": "model_runner", "msg": f"Recomputed splits: best Stratified ROC-AUC {top_strat['ROC_AUC']:.4f} ({top_strat['Model']})"},
        {"ts": "SIGNAL", "level": "INFO" if sig_audit["significant_count"] > 0 else "WARN", "source": "signal_audit", "msg": f"{sig_audit['significant_count']}/{sig_audit['total_tested']} features p < 0.05 (max MI {sig_audit['max_mutual_info']:.4f})"},
        {"ts": "AUDIT", "level": "WARN" if (flags_na or pay_gt or sig_audit["udp_with_tcp_flags"]) else "INFO", "source": "physical_audit", "msg": f"Payload > Pkt_Size: {pay_gt:,} | UDP w/ TCP Flags: {sig_audit['udp_with_tcp_flags']:,} | Missing Flags: {flags_na:,}"},
        {"ts": "GATE", "level": "WARN", "source": "provenance_gate", "msg": "Custom CSV active: confirm label semantics and provenance externally"},
    ]
    return get_bootstrap()


@app.post("/api/reset-dataset")
def reset_dataset() -> dict[str, Any]:
    _ACTIVE_STATE["df"] = _DEFAULT_DF
    _ACTIVE_STATE["dataset_name"] = "iot_traffic_data.csv (workspace default)"
    _ACTIVE_STATE["is_custom"] = False
    _ACTIVE_STATE["results"] = _DEFAULT_RESULTS
    _ACTIVE_STATE["audit_log"] = _default_audit_log()
    return get_bootstrap()
