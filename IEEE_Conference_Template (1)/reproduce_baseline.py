"""Reproduce the 80/20 stratified holdout baseline across five classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from reproduce_common import (
    BASE_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    build_models,
    build_preprocessor,
    compute_metrics,
    load_dataset,
    positive_scores,
    print_environment_info,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce 80/20 stratified holdout baseline.")
    parser.add_argument("--data", type=Path, default=None, help="Path to iot_traffic_data.csv")
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "reproduced_baseline_results.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    print_environment_info()
    df = load_dataset(args.data)
    X, y = df[FEATURES], df[TARGET_COL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    rows = []
    for name, clf in build_models(n_trees=50, lr_iter=1000, include_svm=True).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        scores = positive_scores(pipe, X_test)
        row = {"Model": name, **compute_metrics(y_test, preds, scores)}
        rows.append(row)

    res_df = pd.DataFrame(rows)
    print(res_df.round(4).to_string(index=False))
    res_df.to_csv(args.out, index=False)
    print(f"Saved baseline reproduction to {args.out}")


if __name__ == "__main__":
    main()
