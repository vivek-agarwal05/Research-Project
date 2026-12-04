"""FastAPI server for the Smart-Home IoT Traffic Research Presentation & Audit Workbench."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analysis_engine import (
    FEATURES,
    TARGET_COL,
    compute_confusion_details,
    compute_eda_payload,
    get_feature_policy_dicts,
    load_default_datasets,
    run_ablation,
    run_verification_checks,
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

app = FastAPI(
    title="Smart-Home IoT Traffic Research Console",
    description="Interactive research presentation and dataset verification workbench.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_DEFAULT_DF, _DEFAULT_RESULTS = load_default_datasets()
_ACTIVE_STATE: dict[str, Any] = {
    "df": _DEFAULT_DF,
    "dataset_name": "iot_traffic_data.csv (workspace default)",
    "is_custom": False,
    "results": _DEFAULT_RESULTS,
    "audit_log": [
        {"ts": "INIT", "level": "INFO", "source": "dataset_loader", "msg": f"Loaded default iot_traffic_data.csv ({len(_DEFAULT_DF):,} × {_DEFAULT_DF.shape[1]})"},
        {"ts": "INIT", "level": "INFO", "source": "results_loader", "msg": "Loaded baseline_model_results.csv, 5fold_cv_results.csv, temporal_holdout_results.csv"},
        {"ts": "INIT", "level": "WARN", "source": "provenance_gate", "msg": "Label (0/1) semantics & capture provenance unverified [Information Required]"},
        {"ts": "INIT", "level": "WARN", "source": "physical_audit", "msg": "Detected 4,553 rows where Payload > Packet_Size (45.53%) and 2,017 missing Flags (20.17%)"},
    ],
}


class AblationRequest(BaseModel):
    feature_subset: str = "baseline"
    port_encoding: str = "numeric"
    flags_strategy: str = "mode"
    split_strategy: str = "stratified"


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/bootstrap")
def get_bootstrap() -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    verification = run_verification_checks(df)
    eda = compute_eda_payload(df)
    rf_cm = get_confusion_matrix(model="Random Forest", split="stratified")

    return {
        "paper": PAPER_META,
        "provenance_diff": PROVENANCE_DIFF,
        "problem_gap": PROBLEM_GAP,
        "methodology": METHODOLOGY_CATALOG,
        "feature_policy": get_feature_policy_dicts(),
        "findings_limitations": FINDINGS_AND_LIMITATIONS,
        "references": REFERENCES,
        "dataset_meta": {
            "name": _ACTIVE_STATE["dataset_name"],
            "is_custom": _ACTIVE_STATE["is_custom"],
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
        },
        "eda": eda,
        "verification": verification,
        "results": _ACTIVE_STATE["results"],
        "confusion_matrix": rf_cm,
        "audit_log": _ACTIVE_STATE["audit_log"],
    }


@app.get("/api/eda")
def get_filtered_eda(
    device: str = Query("All"),
    protocol: str = Query("All"),
    activity: str = Query("All"),
    flags: str = Query("All"),
) -> dict[str, Any]:
    df: pd.DataFrame = _ACTIVE_STATE["df"]
    return compute_eda_payload(df, device=device, protocol=protocol, activity=activity, flags=flags)


@app.get("/api/confusion-matrix")
def get_confusion_matrix(
    model: str = Query("Random Forest"),
    split: str = Query("stratified"),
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
    res = run_ablation(
        df,
        feature_subset=req.feature_subset,
        port_encoding=req.port_encoding,
        flags_strategy=req.flags_strategy,
        split_strategy=req.split_strategy,
    )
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


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    filename = file.filename or "uploaded.csv"
    try:
        compression = "gzip" if filename.endswith(".gz") else None
        df = pd.read_csv(io.BytesIO(raw), compression=compression)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    missing = [c for c in FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded dataset is missing required columns: {missing}",
        )

    _ACTIVE_STATE["df"] = df
    _ACTIVE_STATE["dataset_name"] = filename
    _ACTIVE_STATE["is_custom"] = True
    _ACTIVE_STATE["audit_log"].insert(
        0,
        {
            "ts": "UPLOAD",
            "level": "INFO",
            "source": "dataset_loader",
            "msg": f"Loaded custom dataset {filename} ({len(df):,} × {df.shape[1]})",
        },
    )
    return get_bootstrap()


@app.post("/api/reset-dataset")
def reset_dataset() -> dict[str, Any]:
    _ACTIVE_STATE["df"] = _DEFAULT_DF
    _ACTIVE_STATE["dataset_name"] = "iot_traffic_data.csv (workspace default)"
    _ACTIVE_STATE["is_custom"] = False
    _ACTIVE_STATE["audit_log"].insert(
        0,
        {
            "ts": "RESET",
            "level": "INFO",
            "source": "dataset_loader",
            "msg": "Restored default iot_traffic_data.csv",
        },
    )
    return get_bootstrap()
