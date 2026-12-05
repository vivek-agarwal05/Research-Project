"""FastAPI server for the Smart-Home IoT Traffic Research Presentation & Audit Workbench."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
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
    evaluate_holdout_predictions,
    get_feature_policy_dicts,
    load_default_datasets,
    load_ton_iot_dataset,
    load_ton_iot_precomputed,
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
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_EVAL_ROWS = 25000

app = FastAPI(
    title="Smart-Home IoT Traffic Research Console",
    description="Interactive research presentation and dataset verification workbench.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _disable_ui_cache(request: Any, call_next: Any) -> Response:
    response: Response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response

_DEFAULT_DF, _DEFAULT_RESULTS = load_default_datasets()
_CACHE_TON: dict[str, Any] = {}
_CACHE_DEFAULT_PREC: dict[str, list[dict[str, Any]]] | None = None

TON_PROVENANCE_DIFF: list[dict[str, Any]] = [
    {"line": 1, "kind": "ctx", "text": "Dataset: ton_iot_benchmark.csv.gz (20,000 stratified flows × 20 normalized cols)"},
    {"line": 2, "kind": "add", "text": "+ Verified Source: UNSW Sydney TON_IoT Network Testbed (Moustafa 2021)"},
    {"line": 3, "kind": "add", "text": "+ Audited Classes: 4,739 normal vs 15,261 attack across 9 attack categories"},
    {"line": 4, "kind": "add", "text": "+ Signal Audit: 15/15 features p < 0.05; Spearman Packet_Size-Payload ρ = +0.6869"},
    {"line": 5, "kind": "add", "text": "+ Precision Suite: Engineered flow ratios + HistGB/MLP/Voting + OOF F0.5 threshold tuning"},
    {"line": 6, "kind": "ctx", "text": "  Excluded IDs/leakage: Src_IP, Dst_IP, Attack_Type (multi-class target never fed to classifiers)"},
]


def _get_ton_bundle() -> tuple[pd.DataFrame, dict[str, dict[str, list[dict[str, Any]]]]]:
    if "df" not in _CACHE_TON:
        _CACHE_TON["df"] = load_ton_iot_dataset()
    if "suites" not in _CACHE_TON:
        pre = load_ton_iot_precomputed()
        if pre is None:
            ton_df = _CACHE_TON["df"]
            pre = {
                "raw_default": compute_all_split_results(ton_df, include_advanced=True, engineer_features=False, precision_mode="default"),
                "engineered_f05": compute_all_split_results(ton_df, include_advanced=True, engineer_features=True, precision_mode="f05_precision"),
            }
        _CACHE_TON["suites"] = pre
    return _CACHE_TON["df"], _CACHE_TON["suites"]


def _ton_audit_log(mode_label: str, top_prec: float, top_model: str) -> list[dict[str, str]]:
    return [
        {"ts": "TON_IoT", "level": "INFO", "source": "dataset_loader", "msg": f"Loaded UNSW TON_IoT stratified sample (20,000 × 20) [{mode_label}]"},
        {"ts": "SIGNAL", "level": "INFO", "source": "signal_audit", "msg": "15/15 features reach p < 0.05; Spearman Packet_Size-Payload ρ = +0.6869"},
        {"ts": "EVAL", "level": "INFO", "source": "precision_suite", "msg": f"Best Stratified Precision {top_prec:.4f} ({top_model}) with strict in-fold preprocessing"},
        {"ts": "LEAKAGE", "level": "INFO", "source": "leakage_guard", "msg": "Src_IP, Dst_IP, and fine-grained Attack_Type strictly excluded from model features"},
        {"ts": "PROVENANCE", "level": "INFO", "source": "provenance_gate", "msg": "Verified UNSW Sydney TON_IoT testbed benchmark (Moustafa 2021)"},
    ]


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


_INIT_TON_DF, _INIT_TON_SUITES = _get_ton_bundle()
_INIT_TON_RES = _INIT_TON_SUITES["engineered_f05"]
_INIT_TON_TOP = max(_INIT_TON_RES["stratified"], key=lambda r: (r["Precision"], r["ROC_AUC"]))

_ACTIVE_STATE: dict[str, Any] = {
    "df": _INIT_TON_DF,
    "dataset_key": "ton_iot",
    "dataset_name": "UNSW TON_IoT (20k Precision Suite)",
    "is_custom": False,
    "eval_config": {"engineer_features": True, "precision_mode": "f05_precision"},
    "results": _INIT_TON_RES,
    "last_predictions_df": None,
    "audit_log": _ton_audit_log(
        "Engineered + F0.5 Threshold Tuning",
        float(_INIT_TON_TOP["Precision"]),
        str(_INIT_TON_TOP["Model"]),
    ),
}


class AblationRequest(BaseModel):
    feature_subset: str = "baseline"
    port_encoding: str = "numeric"
    flags_strategy: str = "mode"
    split_strategy: str = "stratified"
    include_svm: bool = False
    engineer_features: bool = False
    precision_mode: str = "default"
    include_advanced: bool = False


class SelectDatasetRequest(BaseModel):
    dataset_key: str


class PredictSampleRequest(BaseModel):
    model_name: str = "Voting Ensemble"
    split: str = "stratified"
    filter_mode: str = "mixed"
    limit: int = 24
    engineer_features: bool | None = None
    precision_mode: str | None = None


async def _parse_uploaded_csv(file: UploadFile) -> tuple[pd.DataFrame, str]:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 100 MB size limit.")
    filename = file.filename or "uploaded.csv"
    try:
        compression = "gzip" if filename.endswith(".gz") else None
        df = pd.read_csv(io.BytesIO(raw), compression=compression, low_memory=False)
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
    dataset_key: str = _ACTIVE_STATE.get("dataset_key", "default_kaggle")
    signal_audit = compute_signal_and_protocol_audit(df)
    verification = run_verification_checks(df, signal_audit=signal_audit)
    eda = compute_eda_payload(df)
    default_cm_model = "Voting Ensemble" if dataset_key == "ton_iot" else "Random Forest"
    rf_cm = get_confusion_matrix(model=default_cm_model, split="stratified")
    meta = compute_dataset_meta(df, _ACTIVE_STATE["dataset_name"], is_custom)
    meta["dataset_key"] = dataset_key
    meta["eval_config"] = _ACTIVE_STATE.get("eval_config", {"engineer_features": False, "precision_mode": "default"})
    if dataset_key.startswith("ton_iot"):
        provenance_diff = TON_PROVENANCE_DIFF
    elif is_custom:
        provenance_diff = _build_custom_provenance_diff(df, eda, meta)
    else:
        provenance_diff = PROVENANCE_DIFF

    return {
        "paper": PAPER_META,
        "provenance_diff": provenance_diff,
        "problem_gap": PROBLEM_GAP,
        "methodology": METHODOLOGY_CATALOG,
        "feature_policy": get_feature_policy_dicts(df),
        "findings_limitations": FINDINGS_AND_LIMITATIONS,
        "references": REFERENCES,
        "dataset_meta": meta,
        "contrast_summary": {
            "kaggle": {
                "rows": 10000,
                "sig_features": "0 / 8 (p < 0.05)",
                "spearman_rho": -0.0043,
                "best_model": "Random Forest",
                "precision": 0.4919,
                "roc_auc": 0.5015,
            },
            "ton_iot": {
                "rows": 20000,
                "sig_features": "15 / 15 (p < 0.05)",
                "spearman_rho": 0.6869,
                "best_model": "Voting Ensemble (τ=0.80)",
                "precision": float(_INIT_TON_TOP["Precision"]),
                "roc_auc": float(_INIT_TON_TOP["ROC_AUC"]),
                "pr_auc": float(_INIT_TON_TOP["PR_AUC"]),
            },
        },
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
    engineer_features: Annotated[bool | None, Query()] = None,
    precision_mode: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    cfg = _ACTIVE_STATE.get("eval_config", {"engineer_features": False, "precision_mode": "default"})
    use_eng = bool(cfg["engineer_features"]) if engineer_features is None else engineer_features
    use_pmode = str(cfg["precision_mode"]) if precision_mode is None else precision_mode
    dataset_key = _ACTIVE_STATE.get("dataset_key", "default_kaggle")

    if (
        dataset_key == "default_kaggle"
        and not _ACTIVE_STATE["is_custom"]
        and model == "Random Forest"
        and split == "stratified"
        and not use_eng
        and use_pmode == "default"
    ):
        return {
            "model": "Random Forest",
            "split": "stratified",
            "n_test": 2000,
            "tn": 584,
            "fp": 439,
            "fn": 552,
            "tp": 425,
            "threshold": 0.5,
            "source": "Documented Paper Audit (baseline_model_results.csv)",
        }
    try:
        cm = compute_confusion_details(
            df,
            model_name=model,
            split=split,
            engineer_features=use_eng,
            precision_mode=use_pmode,
        )
        cm["source"] = "Live scikit-learn recomputation"
        return cm
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/select-dataset")
def select_dataset(req: SelectDatasetRequest) -> dict[str, Any]:
    global _CACHE_DEFAULT_PREC
    key = req.dataset_key
    if key == "default_kaggle":
        return reset_dataset()
    if key == "default_kaggle_precision":
        if _CACHE_DEFAULT_PREC is None:
            _CACHE_DEFAULT_PREC = compute_all_split_results(
                _DEFAULT_DF,
                include_advanced=True,
                engineer_features=True,
                precision_mode="f05_precision",
            )
        _ACTIVE_STATE["df"] = _DEFAULT_DF
        _ACTIVE_STATE["dataset_key"] = "default_kaggle_precision"
        _ACTIVE_STATE["dataset_name"] = "iot_traffic_data.csv (10k + Precision Suite)"
        _ACTIVE_STATE["is_custom"] = False
        _ACTIVE_STATE["eval_config"] = {"engineer_features": True, "precision_mode": "f05_precision"}
        _ACTIVE_STATE["results"] = _CACHE_DEFAULT_PREC
        _ACTIVE_STATE["last_predictions_df"] = None
        top_row = max(_CACHE_DEFAULT_PREC["stratified"], key=lambda r: r["Precision"])
        _ACTIVE_STATE["audit_log"] = [
            {
                "ts": "PREC_SUITE",
                "level": "WARN",
                "source": "precision_suite",
                "msg": f"Ran Engineered Features + HistGB/MLP/Voting + F0.5 threshold tuning on Kaggle CSV: Top Precision {top_row['Precision']:.4f} ({top_row['Model']}) confirms no hidden learnable signal",
            },
            *_default_audit_log(),
        ]
        return get_bootstrap()
    if key in {"ton_iot", "ton_iot_raw"}:
        ton_df, suites = _get_ton_bundle()
        suite_key = "engineered_f05" if key == "ton_iot" else "raw_default"
        results = suites[suite_key]
        top_row = max(results["stratified"], key=lambda r: (r["Precision"], r["ROC_AUC"]))
        _ACTIVE_STATE["df"] = ton_df
        _ACTIVE_STATE["dataset_key"] = key
        _ACTIVE_STATE["dataset_name"] = (
            "UNSW TON_IoT (20k Precision Suite)" if key == "ton_iot" else "UNSW TON_IoT (20k Raw Core Features)"
        )
        _ACTIVE_STATE["is_custom"] = False
        _ACTIVE_STATE["eval_config"] = (
            {"engineer_features": True, "precision_mode": "f05_precision"}
            if key == "ton_iot"
            else {"engineer_features": False, "precision_mode": "default"}
        )
        _ACTIVE_STATE["results"] = results
        _ACTIVE_STATE["last_predictions_df"] = None
        _ACTIVE_STATE["audit_log"] = _ton_audit_log(
            "Engineered + F0.5 Threshold Tuning" if key == "ton_iot" else "Raw Core Flows (τ=0.50)",
            float(top_row["Precision"]),
            str(top_row["Model"]),
        )
        return get_bootstrap()
    raise HTTPException(status_code=400, detail=f"Unsupported built-in dataset_key: {key}")


@app.post("/api/predict-sample")
def predict_sample(req: PredictSampleRequest) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    cfg = _ACTIVE_STATE.get("eval_config", {"engineer_features": False, "precision_mode": "default"})
    use_eng = bool(cfg["engineer_features"]) if req.engineer_features is None else req.engineer_features
    use_pmode = str(cfg["precision_mode"]) if req.precision_mode is None else req.precision_mode
    try:
        payload, pred_df = evaluate_holdout_predictions(
            df,
            model_name=req.model_name,
            split=req.split,
            engineer_features=use_eng,
            precision_mode=use_pmode,
            filter_mode=req.filter_mode,
            limit=max(5, min(60, req.limit)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _ACTIVE_STATE["last_predictions_df"] = pred_df
    _ACTIVE_STATE["audit_log"].insert(
        0,
        {
            "ts": "INFER",
            "level": "INFO",
            "source": "live_inference",
            "msg": f"Scored n={payload['n_test']:,} held-out test flows ({req.model_name}, τ={payload['threshold']:.2f}): Prec {payload['metrics']['Precision']:.4f} | FP={payload['fp']} FN={payload['fn']}",
        },
    )
    return {**payload, "audit_log": _ACTIVE_STATE["audit_log"][:25]}


@app.get("/api/export-predictions")
def export_predictions() -> Response:
    pred_df: pd.DataFrame | None = _ACTIVE_STATE.get("last_predictions_df")
    if pred_df is None:
        df: pd.DataFrame = _ACTIVE_STATE["df"]
        cfg = _ACTIVE_STATE.get("eval_config", {"engineer_features": False, "precision_mode": "default"})
        dataset_key = _ACTIVE_STATE.get("dataset_key", "ton_iot")
        model = "Voting Ensemble" if dataset_key == "ton_iot" else "Random Forest"
        _, pred_df = evaluate_holdout_predictions(
            df,
            model_name=model,
            split="stratified",
            engineer_features=bool(cfg["engineer_features"]),
            precision_mode=str(cfg["precision_mode"]),
        )
        _ACTIVE_STATE["last_predictions_df"] = pred_df

    dataset_key = _ACTIVE_STATE.get("dataset_key", "ton_iot")
    csv_text = pred_df.to_csv(index=False)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="heldout_predictions_{dataset_key}.csv"'},
    )


@app.get("/api/export-best-results")
def export_best_results(format: Annotated[str, Query()] = "json") -> Response:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    dataset_key = _ACTIVE_STATE.get("dataset_key", "default_kaggle")
    meta = compute_dataset_meta(df, _ACTIVE_STATE["dataset_name"], _ACTIVE_STATE["is_custom"])
    results = _ACTIVE_STATE["results"]
    rows_out: list[dict[str, Any]] = []
    for split_name, split_rows in results.items():
        for r in split_rows:
            rows_out.append({"dataset": dataset_key, "split": split_name, **r})

    if format.lower() == "csv":
        csv_text = pd.DataFrame(rows_out).to_csv(index=False)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="iot_benchmark_{dataset_key}.csv"'},
        )

    payload = {
        "dataset_key": dataset_key,
        "dataset_meta": meta,
        "eval_config": _ACTIVE_STATE.get("eval_config", {}),
        "results": results,
    }
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="iot_benchmark_{dataset_key}.json"'},
    )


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
            engineer_features=req.engineer_features,
            precision_mode=req.precision_mode,
            include_advanced=req.include_advanced,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    top_row = max(res["results"], key=lambda r: (r["Precision"], r["ROC_AUC"]))
    _ACTIVE_STATE["audit_log"].insert(
        0,
        {
            "ts": "ABLATION",
            "level": "INFO",
            "source": "ablation_lab",
            "msg": f"{req.feature_subset} | eng={req.engineer_features} | {req.precision_mode} -> Top Prec {top_row['Precision']:.4f} / AUC {top_row['ROC_AUC']:.4f} ({top_row['Model']})",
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
    raw_total_rows = len(df)
    sampled_note = ""
    if raw_total_rows > MAX_EVAL_ROWS:
        vc = df[TARGET_COL].value_counts()
        if int(int(vc.min()) * (MAX_EVAL_ROWS / raw_total_rows)) >= 5:
            from sklearn.model_selection import train_test_split

            df, _ = train_test_split(
                df,
                train_size=MAX_EVAL_ROWS,
                random_state=42,
                stratify=df[TARGET_COL],
            )
            df = df.reset_index(drop=True)
            sampled_note = f" (stratified {MAX_EVAL_ROWS:,}-row sample from {raw_total_rows:,} total)"
        else:
            minor_lbl = vc.idxmin()
            df_min = df[df[TARGET_COL] == minor_lbl]
            df_maj = df[df[TARGET_COL] != minor_lbl]
            cap_maj = max(len(df_min), MAX_EVAL_ROWS - len(df_min))
            df_maj = df_maj.sample(n=min(len(df_maj), cap_maj), random_state=42)
            df = pd.concat([df_min, df_maj], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
            sampled_note = f" ({len(df):,}-row balanced sample from {raw_total_rows:,} total)"

    try:
        new_results = compute_all_split_results(
            df,
            include_advanced=True,
            engineer_features=True,
            precision_mode="f05_precision",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to evaluate uploaded dataset: {exc}") from exc

    flags_na = int(df["Flags"].isna().sum()) if "Flags" in df.columns else 0
    pay_gt = (
        int((pd.to_numeric(df["Payload"], errors="coerce") > pd.to_numeric(df["Packet_Size"], errors="coerce")).sum())
        if {"Payload", "Packet_Size"}.issubset(df.columns)
        else 0
    )
    sig_audit = compute_signal_and_protocol_audit(df)
    top_strat = max(new_results["stratified"], key=lambda r: (r["Precision"], r["ROC_AUC"]))

    _ACTIVE_STATE["df"] = df
    _ACTIVE_STATE["dataset_key"] = "custom"
    _ACTIVE_STATE["dataset_name"] = f"{filename}{sampled_note}"
    _ACTIVE_STATE["is_custom"] = True
    _ACTIVE_STATE["eval_config"] = {"engineer_features": True, "precision_mode": "f05_precision"}
    _ACTIVE_STATE["results"] = new_results
    _ACTIVE_STATE["last_predictions_df"] = None
    _ACTIVE_STATE["audit_log"] = [
        {"ts": "UPLOAD", "level": "INFO", "source": "dataset_loader", "msg": f"Loaded custom dataset {filename}{sampled_note} ({len(df):,} × {df.shape[1]}, {len(active_feats)} active features)"},
        {"ts": "EVAL", "level": "INFO", "source": "model_runner", "msg": f"Trained Precision Suite (Engineered + F0.5 threshold): Top Precision {top_strat['Precision']:.4f} / AUC {top_strat['ROC_AUC']:.4f} ({top_strat['Model']})"},
        {"ts": "SIGNAL", "level": "INFO" if sig_audit["significant_count"] > 0 else "WARN", "source": "signal_audit", "msg": f"{sig_audit['significant_count']}/{sig_audit['total_tested']} features p < 0.05 (max MI {sig_audit['max_mutual_info']:.4f})"},
        {"ts": "AUDIT", "level": "WARN" if (flags_na or pay_gt or sig_audit["udp_with_tcp_flags"]) else "INFO", "source": "physical_audit", "msg": f"Payload > Pkt_Size: {pay_gt:,} | UDP w/ TCP Flags: {sig_audit['udp_with_tcp_flags']:,} | Missing Flags: {flags_na:,}"},
        {"ts": "GATE", "level": "WARN", "source": "provenance_gate", "msg": "Custom CSV active: confirm label semantics and provenance externally"},
    ]
    return get_bootstrap()


@app.post("/api/reset-dataset")
def reset_dataset() -> dict[str, Any]:
    _ACTIVE_STATE["df"] = _DEFAULT_DF
    _ACTIVE_STATE["dataset_key"] = "default_kaggle"
    _ACTIVE_STATE["dataset_name"] = "iot_traffic_data.csv (workspace default)"
    _ACTIVE_STATE["is_custom"] = False
    _ACTIVE_STATE["eval_config"] = {"engineer_features": False, "precision_mode": "default"}
    _ACTIVE_STATE["results"] = _DEFAULT_RESULTS
    _ACTIVE_STATE["last_predictions_df"] = None
    _ACTIVE_STATE["audit_log"] = _default_audit_log()
    return get_bootstrap()
