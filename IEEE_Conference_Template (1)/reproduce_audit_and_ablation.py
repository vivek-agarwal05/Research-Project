"""Reproduce statistical independence tests, physical consistency audits, and feature ablations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from reproduce_common import BASE_DIR, load_dataset, print_environment_info

import sys

CONSOLE_DIR = BASE_DIR.parent / "iot_research_console"
sys.path.insert(0, str(CONSOLE_DIR))
from analysis_engine import compute_signal_and_protocol_audit, run_ablation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run protocol/signal audit and feature ablations.")
    parser.add_argument("--data", type=Path, default=None, help="Path to iot_traffic_data.csv")
    args = parser.parse_args()

    print_environment_info()
    df = load_dataset(args.data)

    audit = compute_signal_and_protocol_audit(df)
    print("\n=== Physical Protocol & Coupling Audit ===")
    print(f"UDP w/ TCP flags : {audit['udp_with_tcp_flags']:,} / {audit['udp_total']:,} ({audit['udp_with_tcp_flags_pct']:.2f}%)")
    print(f"Protocol-Flags p : {audit['protocol_flags_p']:.4f} (chi2={audit['protocol_flags_chi2']:.4f})")
    print(f"Packet_Size-Pay r: {audit['packet_payload_corr']:+.5f}")
    print(f"Features p < 0.05: {audit['significant_count']} / {audit['total_tested']} (max MI={audit['max_mutual_info']:.5f})")

    print("\n=== Feature-Target Statistical Independence ===")
    print(pd.DataFrame(audit["feature_tests"]).to_string(index=False))

    configs = [
        ("Baseline (8 features)", dict(feature_subset="baseline", port_encoding="numeric", flags_strategy="mode", split_strategy="stratified")),
        ("Numeric Only (4)", dict(feature_subset="numeric_only", port_encoding="numeric", flags_strategy="mode", split_strategy="stratified")),
        ("Categorical Only (4)", dict(feature_subset="categorical_only", port_encoding="numeric", flags_strategy="mode", split_strategy="stratified")),
        ("Service-Port Buckets + Flags Indicator", dict(feature_subset="baseline", port_encoding="buckets", flags_strategy="indicator", split_strategy="stratified")),
        ("Drop Flags Column", dict(feature_subset="baseline", port_encoding="numeric", flags_strategy="drop", split_strategy="stratified")),
        ("Leakage Stress Test (+ Src_IP, Dst_IP)", dict(feature_subset="leakage_ip_test", port_encoding="numeric", flags_strategy="mode", split_strategy="stratified")),
        ("Device-Grouped 5-Fold (GroupKFold)", dict(feature_subset="baseline", port_encoding="numeric", flags_strategy="mode", split_strategy="device_group")),
    ]

    summary_rows = []
    for label, cfg in configs:
        res = run_ablation(df, **cfg)
        top = max(res["results"], key=lambda r: r["ROC_AUC"])
        rf = next(r for r in res["results"] if r["Model"] == "Random Forest")
        summary_rows.append(
            {
                "Ablation": label,
                "RF_Acc": rf["Accuracy"],
                "RF_AUC": rf["ROC_AUC"],
                "Top_Model": top["Model"],
                "Top_Acc": top["Accuracy"],
                "Top_AUC": top["ROC_AUC"],
            }
        )

    print("\n=== Controlled Feature & Split Ablations ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
