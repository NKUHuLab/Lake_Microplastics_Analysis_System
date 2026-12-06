"""Grouped cross-validation (study, site, lake) and training-subset sensitivity models."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline

from config import MODEL_FEATURES, OUTPUT_DIR, RANDOM_STATE, RF_PARAMS, TARGET_VARIABLE


def assign_dependency_groups(meta: pd.DataFrame, global_lakes: pd.DataFrame) -> pd.DataFrame:
    """Build study, sampling-site, and nearest-lake grouping identifiers."""
    out = pd.DataFrame(index=meta.index)
    refs = meta["Reference"].ffill().astype(str).str.strip()
    out["study_id"] = pd.factorize(refs, sort=False)[0]

    lon_col = "Longitude" if "Longitude" in meta.columns else "lon"
    lat_col = "Latitude" if "Latitude" in meta.columns else "lat"
    coord_key = meta[lon_col].round(6).astype(str) + "|" + meta[lat_col].round(6).astype(str)
    out["site_id"] = pd.factorize(coord_key, sort=False)[0]

    tree = BallTree(np.radians(global_lakes[["lat", "lon"]].to_numpy()), metric="haversine")
    _, idx = tree.query(np.radians(meta[[lat_col, lon_col]].to_numpy()), k=1)
    out["lake_id"] = idx[:, 0]
    return out


def run_grouped_cv(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, label: str, n_splits: int = 5,
) -> tuple[dict, pd.DataFrame]:
    """Predict each GroupKFold test set using medians estimated inside the fold."""
    splitter = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan, dtype=float)
    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**RF_PARAMS)),
        ])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[test_idx] = pipe.predict(X.iloc[test_idx])
    summary = {
        "grouping": label,
        "n_samples": int(len(y)),
        "n_groups": int(groups.nunique()),
    }
    predictions = pd.DataFrame({
        "grouping": label,
        "training_row_index": X.index,
        "observed_ln": y.to_numpy(),
        "predicted_ln": oof,
    })
    return summary, predictions


def evaluate_subset(
    X: pd.DataFrame, y: pd.Series, mask: np.ndarray, label: str,
) -> tuple[dict, pd.DataFrame]:
    """Predict a diagnostic training subset using 10-fold CV."""
    Xs = X.loc[mask].reset_index(drop=True)
    ys = y.loc[mask].reset_index(drop=True)
    kf = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    oof = np.full(len(ys), np.nan, dtype=float)
    for tr, te in kf.split(Xs):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**RF_PARAMS)),
        ])
        pipe.fit(Xs.iloc[tr], ys.iloc[tr])
        oof[te] = pipe.predict(Xs.iloc[te])
    summary = {"subset": label, "n_records": int(len(ys))}
    predictions = pd.DataFrame({
        "subset": label,
        "training_row_index": X.loc[mask].index,
        "observed_ln": ys.to_numpy(),
        "predicted_ln": oof,
    })
    return summary, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grouped CV and training-subset sensitivity checks.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--water-meta-csv", type=Path, required=True)
    parser.add_argument("--global-lakes-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "validation")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(args.train_csv)
    meta_df = pd.read_csv(args.water_meta_csv)
    global_df = pd.read_csv(args.global_lakes_csv, usecols=["lon", "lat"])

    X = train_df[MODEL_FEATURES]
    y = train_df[TARGET_VARIABLE].astype(float)
    groups_df = assign_dependency_groups(meta_df, global_df)

    cv_results = [
        run_grouped_cv(X, y, groups_df["study_id"], "Study"),
        run_grouped_cv(X, y, groups_df["site_id"], "Sampling site"),
        run_grouped_cv(X, y, groups_df["lake_id"], "Lake"),
    ]
    summaries, predictions = zip(*cv_results)
    out_df = pd.DataFrame(summaries)
    out_df.to_csv(args.output_dir / "grouped_cv_summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        args.output_dir / "grouped_cv_predictions.csv", index=False,
    )
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
