"""Reproduce five-fold stratified cross-validation across five classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from reproduce_common import (
    BASE_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    build_models,
    build_preprocessor,
    load_dataset,
    print_environment_info,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce 5-fold stratified cross-validation.")
    parser.add_argument("--data", type=Path, default=None, help="Path to iot_traffic_data.csv")
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "reproduced_5fold_cv_results.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    print_environment_info()
    df = load_dataset(args.data)
    X, y = df[FEATURES], df[TARGET_COL].astype(int)

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, clf in build_models(n_trees=50, lr_iter=1000, include_svm=True).items():
        r = cross_validate(
            Pipeline([("prep", build_preprocessor()), ("model", clf)]),
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        row: dict[str, object] = {"Model": name}
        for s in scoring:
            row[f"{s}_mean"] = float(r[f"test_{s}"].mean())
            row[f"{s}_std"] = float(r[f"test_{s}"].std(ddof=1))
        rows.append(row)
        print(
            name,
            [(s, round(float(row[f"{s}_mean"]), 4), round(float(row[f"{s}_std"]), 4)) for s in scoring],
            flush=True,
        )

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved 5-fold CV reproduction to {args.out}")


if __name__ == "__main__":
    main()
