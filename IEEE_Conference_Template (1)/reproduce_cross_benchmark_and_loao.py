"""Reproduce cross-benchmark validation (UNSW-NB15, Bot-IoT, CICIoT2023),
bootstrap 95% confidence intervals on UNSW TON_IoT, and Zero-Day
Leave-One-Attack-Family-Out (LOAO) generalization on UNSW TON_IoT.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
CONSOLE_DIR = ROOT_DIR / "iot_research_console"
TEST_DATA_DIR = ROOT_DIR / "test_datasets"
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

import analysis_engine as ae  # noqa: E402


def run_cross_benchmarks() -> None:
    specs = [
        ("UNSW-NB15 (20k)", TEST_DATA_DIR / "unsw_nb15_20k.csv", None),
        ("Bot-IoT (5.94k)", TEST_DATA_DIR / "bot_iot_sample.csv", None),
        ("CICIoT2023 (15.86k)", TEST_DATA_DIR / "ciciot2023_sample.csv", "BenignTraffic"),
    ]
    print("=== PART A: MULTI-TESTBED EXTERNAL BENCHMARKS (Leakage-Free Eng + OOF F0.5) ===")
    for name, path, benign in specs:
        if not path.exists():
            print(f"  [SKIP] Missing {path}")
            continue
        raw = pd.read_csv(path, low_memory=False)
        mapping = ae.suggest_column_mapping(list(raw.columns))
        mapped = ae.apply_column_mapping(raw, mapping, benign_value=benign)
        feats, cats, nums = ae._active_columns(mapped, include_extended=True)
        audit = ae.compute_signal_and_protocol_audit(mapped)
        res = ae.run_ablation(
            mapped,
            feature_subset="baseline",
            engineer_features=True,
            precision_mode="f05_precision",
            include_advanced=True,
        )
        print(
            f"\n[{name}] rows={len(mapped)}, sig={audit['significant_count']}/{audit['total_tested']}, "
            f"max_MI={audit['max_mutual_info']:.5f}, active_feats={len(feats)} "
            f"(cats={len(cats)}, nums={len(nums)})"
        )
        for r in res["results"]:
            if r["Model"] in {"Logistic Regression", "Random Forest", "HistGradientBoosting", "MLP Neural Net", "Voting Ensemble"}:
                print(
                    f"  {r['Model']:21s} tau={r['Threshold']:.2f} "
                    f"Acc={r['Accuracy']:.4f} Prec={r['Precision']:.4f} "
                    f"Rec={r['Recall']:.4f} F1={r['F1']:.4f} "
                    f"AUC={r['ROC_AUC']:.4f} PRAUC={r['PR_AUC']:.4f}"
                )


def run_ton_iot_bootstrap_ci(ton_df: pd.DataFrame, n_boot: int = 1000) -> None:
    print("\n=== PART B: UNSW TON_IoT 1,000-RESAMPLE BOOTSTRAP 95% CI (n_test=4,000) ===")
    for model_name in ("Logistic Regression", "HistGradientBoosting", "Voting Ensemble"):
        _, y_test_s, preds_s, scores_s, tau = ae._fit_evaluate_holdout(
            ton_df,
            model_name=model_name,
            split="stratified",
            engineer_features=True,
            precision_mode="f05_precision",
        )
        y_test = np.asarray(y_test_s)
        preds = np.asarray(preds_s)
        scores = np.asarray(scores_s)
        rng = np.random.default_rng(ae.RANDOM_STATE)
        idx_all = np.arange(len(y_test))
        precs, recs, aucs = [], [], []
        for _ in range(n_boot):
            boot = rng.choice(idx_all, size=len(idx_all), replace=True)
            yb = y_test[boot]
            pb = preds[boot]
            sb = scores[boot]
            precs.append(precision_score(yb, pb, zero_division=0))
            recs.append(recall_score(yb, pb, zero_division=0))
            if len(np.unique(yb)) == 2:
                aucs.append(roc_auc_score(yb, sb))
        lo_p, hi_p = np.percentile(precs, [2.5, 97.5])
        lo_r, hi_r = np.percentile(recs, [2.5, 97.5])
        lo_a, hi_a = np.percentile(aucs, [2.5, 97.5])
        print(
            f"  {model_name:21s} tau={tau:.2f} "
            f"Prec={precision_score(y_test, preds):.4f} [{lo_p:.4f}, {hi_p:.4f}] | "
            f"Rec={recall_score(y_test, preds):.4f} [{lo_r:.4f}, {hi_r:.4f}] | "
            f"AUC={roc_auc_score(y_test, scores):.4f} [{lo_a:.4f}, {hi_a:.4f}]"
        )


def run_ton_iot_loao(ton_df: pd.DataFrame) -> None:
    print("\n=== PART C: UNSW TON_IoT ZERO-DAY LEAVE-ONE-ATTACK-FAMILY-OUT (LOAO) ===")
    benign_df = ton_df[ton_df["Attack_Type"] == "normal"].copy()
    attack_df = ton_df[ton_df["Attack_Type"] != "normal"].copy()
    b_train, b_test = train_test_split(
        benign_df, test_size=ae.TEST_SIZE, random_state=ae.RANDOM_STATE
    )
    families = [f for f in attack_df["Attack_Type"].value_counts().index.tolist()]
    for model_name in ("HistGradientBoosting", "Voting Ensemble"):
        print(f"\n--- LOAO Model: {model_name} (Eng + OOF F0.5 tuned on SEEN families only) ---")
        recs, precs, f1s, aucs, accs = [], [], [], [], []
        for fam in families:
            seen_atk = attack_df[attack_df["Attack_Type"] != fam]
            unseen_atk = attack_df[attack_df["Attack_Type"] == fam]
            train_raw = pd.concat([b_train, seen_atk], ignore_index=True)
            test_raw = pd.concat([b_test, unseen_atk], ignore_index=True)

            feats, cats, nums = ae._active_columns(ton_df, include_extended=True)
            train_eng, cats_eng, nums_eng = ae.engineer_flow_features(train_raw[feats], cats, nums)
            test_eng, _, _ = ae.engineer_flow_features(test_raw[feats], cats, nums)
            x_cols = cats_eng + nums_eng
            y_train = train_raw[ae.TARGET_COL].astype(int)
            y_test = test_raw[ae.TARGET_COL].astype(int)

            specs = ae._build_model_specs(
                n_trees=100,
                lr_iter=1000,
                include_svm=False,
                include_advanced=True,
                mlp_early_stopping=True,
            )

            def _make_pipe(clf: object) -> Pipeline:
                return Pipeline(
                    [
                        ("prep", ae.build_preprocessor(cats_eng, nums_eng, dense_output=True)),
                        ("model", clf),
                    ]
                )

            tau = ae._tune_precision_threshold(
                _make_pipe, train_eng[x_cols], y_train, specs[model_name]
            )
            pipe = _make_pipe(specs[model_name])
            pipe.fit(train_eng[x_cols], y_train)
            preds, scores = ae._predict_with_optional_threshold(pipe, test_eng[x_cols], tau)
            cm = confusion_matrix(y_test, preds, labels=[0, 1])
            tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, scores)
            accs.append(acc)
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
            aucs.append(auc)
            print(
                f"  Held-out={fam:12s} (n_atk={len(unseen_atk):4d}, n_ben={len(b_test):3d}) "
                f"tau={tau:.2f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} AUC={auc:.4f} "
                f"[TN={tn} FP={fp} FN={fn} TP={tp}]"
            )
        print(
            f"  MEAN across {len(families)} unseen families: "
            f"Prec={np.mean(precs):.4f} Rec={np.mean(recs):.4f} "
            f"F1={np.mean(f1s):.4f} AUC={np.mean(aucs):.4f} Acc={np.mean(accs):.4f}"
        )


def main() -> None:
    loao_only = "--loao-only" in sys.argv
    if not loao_only:
        run_cross_benchmarks()
    ton_df = ae.load_ton_iot_dataset()
    if not loao_only:
        run_ton_iot_bootstrap_ci(ton_df)
    run_ton_iot_loao(ton_df)


if __name__ == "__main__":
    main()
