"""Grouped cross-validation (study, site, lake) and training-subset sensitivity models."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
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


def run_grouped_cv(X: pd.DataFrame, y: pd.Series, groups: pd.Series, label: str, n_splits: int = 5) -> dict:
    """Evaluate GroupKFold out-of-fold performance with in-fold median imputation."""
    splitter = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan, dtype=float)
    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**RF_PARAMS)),
        ])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[test_idx] = pipe.predict(X.iloc[test_idx])
    return {
        "grouping": label,
        "n_samples": int(len(y)),
        "n_groups": int(groups.nunique()),
        "oof_pearson_r": float(pearsonr(y, oof).statistic),
        "oof_r2": float(r2_score(y, oof)),
        "oof_rmse_ln": float(np.sqrt(mean_squared_error(y, oof))),
    }


def evaluate_subset(X: pd.DataFrame, y: pd.Series, mask: np.ndarray, label: str) -> dict:
    """Evaluate 10-fold CV performance on a diagnostic training subset."""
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
    return {
        "subset": label,
        "n_records": int(len(ys)),
        "cv_pearson_r": float(pearsonr(ys, oof).statistic),
        "cv_r2": float(r2_score(ys, oof)),
        "cv_rmse_ln": float(np.sqrt(mean_squared_error(ys, oof))),
    }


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

    cv_rows = [
        run_grouped_cv(X, y, groups_df["study_id"], "Study"),
        run_grouped_cv(X, y, groups_df["site_id"], "Sampling site"),
        run_grouped_cv(X, y, groups_df["lake_id"], "Lake"),
    ]
    out_df = pd.DataFrame(cv_rows)
    out_df.to_csv(args.output_dir / "grouped_cv_summary.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
