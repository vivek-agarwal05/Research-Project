"""Reproduce the contrastive Kaggle vs. UNSW TON_IoT Precision benchmark suite.

Evaluates:
1. Statistical Signal & Protocol Integrity Audit (iot_traffic_data.csv vs TON_IoT)
2. Domain Feature Engineering + New Estimators (HistGradientBoosting, MLP Neural Net, Soft Voting)
3. Out-of-Fold Training Validation F0.5 Threshold Optimization for Precision
4. Ports-Excluded ("no_ports") Behavioral Generalization Ablation on TON_IoT
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
CONSOLE_DIR = ROOT_DIR / "iot_research_console"
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

import analysis_engine as ae  # noqa: E402


def _print_rows(title: str, rows: list[dict[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Model':22s} {'tau':>5s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'AUC':>7s} {'PRAUC':>7s}")
    for r in rows:
        print(
            f"{str(r['Model']):22s} "
            f"{float(r.get('Threshold', 0.5)):5.2f} "
            f"{float(r['Accuracy']):7.4f} "
            f"{float(r['Precision']):7.4f} "
            f"{float(r['Recall']):7.4f} "
            f"{float(r['F1']):7.4f} "
            f"{float(r['ROC_AUC']):7.4f} "
            f"{float(r['PR_AUC']):7.4f}"
        )


def main() -> None:
    kaggle_df, _ = ae.load_default_datasets()
    ton_df = ae.load_ton_iot_dataset()

    for label, frame in [("Kaggle iot_traffic_data.csv (10k)", kaggle_df), ("UNSW TON_IoT Sample (20k)", ton_df)]:
        audit = ae.compute_signal_and_protocol_audit(frame)
        print(f"\n--- Signal Audit: {label} ---")
        print(
            f"  Significant features: {audit['significant_count']}/{audit['total_tested']} (max MI={audit['max_mutual_info']:.5f})"
        )
        print(
            f"  Packet_Size vs Payload: Pearson r={audit['packet_payload_corr']:+.5f}, "
            f"Spearman rho={audit.get('packet_payload_spearman', 0.0):+.5f}"
        )
        print(f"  UDP with raw TCP flag tokens: {audit['udp_with_tcp_flags']}/{audit['udp_total']}")

    res_kag = ae.run_ablation(
        kaggle_df,
        feature_subset="baseline",
        engineer_features=True,
        precision_mode="f05_precision",
        include_advanced=True,
    )
    _print_rows("Kaggle 10k + Engineered Features + New Models + F0.5 Tuning", res_kag["results"])

    res_ton_raw = ae.run_ablation(
        ton_df,
        feature_subset="baseline",
        engineer_features=False,
        precision_mode="default",
        include_advanced=True,
    )
    _print_rows("UNSW TON_IoT 20k · Raw Core Features (tau=0.50)", res_ton_raw["results"])

    res_ton_eng = ae.run_ablation(
        ton_df,
        feature_subset="baseline",
        engineer_features=True,
        precision_mode="f05_precision",
        include_advanced=True,
    )
    _print_rows("UNSW TON_IoT 20k · Engineered Features + F0.5 Precision Tuning", res_ton_eng["results"])

    res_nop_raw = ae.run_ablation(
        ton_df,
        feature_subset="no_ports",
        engineer_features=False,
        precision_mode="default",
        include_advanced=True,
    )
    _print_rows("UNSW TON_IoT 20k · No-Ports Behavioral Baseline (Raw)", res_nop_raw["results"])

    res_nop_eng = ae.run_ablation(
        ton_df,
        feature_subset="no_ports",
        engineer_features=True,
        precision_mode="f05_precision",
        include_advanced=True,
    )
    _print_rows("UNSW TON_IoT 20k · No-Ports Behavioral + Engineered + F0.5 Tuning", res_nop_eng["results"])

    cm_voting = ae.compute_confusion_details(
        ton_df,
        model_name="Voting Ensemble",
        split="stratified",
        engineer_features=True,
        precision_mode="f05_precision",
    )
    print("\n--- TON_IoT Voting Ensemble Holdout Confusion Matrix (n=4,000) ---")
    print(
        f"  TN={cm_voting['tn']} FP={cm_voting['fp']} FN={cm_voting['fn']} TP={cm_voting['tp']} "
        f"(tau={cm_voting['threshold']:.2f}, Prec={cm_voting['metrics']['Precision']:.4f}, "
        f"Rec={cm_voting['metrics']['Recall']:.4f}, F1={cm_voting['metrics']['F1']:.4f})"
    )


if __name__ == "__main__":
    main()
