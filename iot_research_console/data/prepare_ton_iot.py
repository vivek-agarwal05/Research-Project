"""Create a compact, reproducible UNSW TON_IoT network benchmark dataset.

Source:
    UNSW Sydney TON_IoT Network Dataset (Moustafa 2021), open-access mirror at
    https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv

This script extracts the 17 non-sparse Zeek flow telemetry and label columns
and draws a reproducible 20,000-row stratified sample across all 10 traffic
classes (`normal` plus 9 IoT/network attack categories) with `random_state=42`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

CONSOLE_DIR = Path(__file__).resolve().parents[1]
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

DEFAULT_URL = "https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv"

CORE_FLOW_COLUMNS = [
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "proto",
    "service",
    "duration",
    "src_bytes",
    "dst_bytes",
    "conn_state",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
    "label",
    "type",
]


def prepare_ton_iot_sample(
    input_path: Path,
    output_path: Path,
    sample_size: int = 20000,
    seed: int = 42,
) -> pd.DataFrame:
    """Read raw TON_IoT network CSV and write a stratified gzip-compressed sample."""
    df = pd.read_csv(input_path, usecols=CORE_FLOW_COLUMNS, low_memory=False)
    sample, _ = train_test_split(
        df,
        train_size=sample_size,
        random_state=seed,
        stratify=df["type"],
    )
    sample = sample.reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False, compression="gzip")
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/tmp/ton_iot_network.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "ton_iot_benchmark.csv.gz",
    )
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precompute-only",
        action="store_true",
        help="Skip sampling from raw CSV and regenerate ton_iot_precomputed.json from existing benchmark gz.",
    )
    args = parser.parse_args()

    if not args.precompute_only:
        sample = prepare_ton_iot_sample(args.input, args.output, args.sample_size, args.seed)
        print(f"Wrote {len(sample):,} rows to {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")
        print("Label counts:", sample["label"].value_counts().to_dict())
        print("Type counts:", sample["type"].value_counts().to_dict())

    import analysis_engine as ae  # local console engine

    ton_df = ae.load_ton_iot_dataset()
    raw_results = ae.compute_all_split_results(
        ton_df,
        include_advanced=True,
        engineer_features=False,
        precision_mode="default",
    )
    tuned_results = ae.compute_all_split_results(
        ton_df,
        include_advanced=True,
        engineer_features=True,
        precision_mode="f05_precision",
    )
    out_json = args.output.parent / "ton_iot_precomputed.json"
    out_json.write_text(
        json.dumps({"raw_default": raw_results, "engineered_f05": tuned_results}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote precomputed TON_IoT evaluation suites to {out_json}")


if __name__ == "__main__":
    main()
