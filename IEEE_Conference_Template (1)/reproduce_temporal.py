"""Reproduce chronological 80/20 holdout evaluation sorted by Timestamp."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from reproduce_common import (
    BASE_DIR,
    FEATURES,
    TARGET_COL,
    build_models,
    build_preprocessor,
    compute_metrics,
    load_dataset,
    positive_scores,
    print_environment_info,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce chronological 80/20 holdout evaluation.")
    parser.add_argument("--data", type=Path, default=None, help="Path to iot_traffic_data.csv")
    parser.add_argument("--include-svm", action="store_true", help="Also evaluate RBF SVM")
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "reproduced_temporal_holdout_results.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    print_environment_info()
    df = load_dataset(args.data).copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    print(f"Temporal cut: train <= {train['Timestamp'].iloc[-1]} | test >= {test['Timestamp'].iloc[0]}")

    rows = []
    for name, clf in build_models(n_trees=100, lr_iter=2000, include_svm=args.include_svm).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        pipe.fit(train[FEATURES], train[TARGET_COL].astype(int))
        preds = pipe.predict(test[FEATURES])
        scores = positive_scores(pipe, test[FEATURES])
        rows.append({"Model": name, **compute_metrics(test[TARGET_COL].astype(int), preds, scores)})

    res_df = pd.DataFrame(rows)
    print(res_df.round(4).to_string(index=False))
    res_df.to_csv(args.out, index=False)
    print(f"Saved chronological holdout reproduction to {args.out}")


if __name__ == "__main__":
    main()
