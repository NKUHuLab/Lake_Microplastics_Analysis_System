"""Train, evaluate, and summarize the global lake microplastic random-forest model."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline

from config import MODEL_FEATURES, OUTPUT_DIR, RANDOM_STATE, RF_PARAMS, SURFACE_LAYER_DEPTH_M, TARGET_VARIABLE

POLLUTION_MODE_LABELS = {
    0: "LIL",
    1: "EIL",
    2: "MSEL",
    3: "Minor",
    4: "FDHL",
    5: "DNSL",
}


def evaluate_holdout(X: pd.DataFrame, y: pd.Series, n_splits: int = 10, test_size: float = 0.2) -> pd.DataFrame:
    """Run repeated random holdout validation with fold-isolated median imputation."""
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=RANDOM_STATE)
    rows = []
    for split_id, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**RF_PARAMS)),
        ])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = pipe.predict(X.iloc[test_idx])
        r_val = float(pearsonr(y.iloc[test_idx], pred).statistic)
        rows.append({
            "split": split_id,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "r2": float(r2_score(y.iloc[test_idx], pred)),
            "pearson_r": r_val,
            "rmse_ln": float(np.sqrt(mean_squared_error(y.iloc[test_idx], pred))),
        })
    return pd.DataFrame(rows)


def fit_full_model(X: pd.DataFrame, y: pd.Series) -> tuple[RandomForestRegressor, pd.Series]:
    """Fit full random-forest model using training-set medians."""
    medians = X.median()
    X_filled = X.fillna(medians)
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_filled, y)
    return model, medians


def predict_lakes(
    model: RandomForestRegressor,
    medians: pd.Series,
    feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """Predict log concentration, abundance, and uniform nominal 5-m surface stock (Area x 5 m)."""
    X_pred = feature_df[MODEL_FEATURES].fillna(medians)
    log_pred = model.predict(X_pred)
    out = pd.DataFrame({
        "prediction": log_pred,
        "MPs": np.exp(log_pred),
    }, index=feature_df.index)
    for col in ("lon", "lat", "Lake_area", "country", "income", "Region"):
        if col in feature_df.columns:
            out[col] = feature_df[col]
    if "Lake_area" in out.columns:
        out["surface_particles_nominal_5m"] = out["MPs"] * out["Lake_area"] * 1e6 * SURFACE_LAYER_DEPTH_M
    return out


def summarize_archived_predictions(pred_csv: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Summarize archived concentrations and pollution modes for Fig. 1a–b."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gp = pd.read_csv(pred_csv)
    p99 = float(np.percentile(gp["MPs"], 99))

    tiers = [
        ("Low (ln(MPs) < 2.0)", gp["prediction"] < 2.0),
        ("Moderate (2.0 <= ln(MPs) <= 4.0)", (gp["prediction"] >= 2.0) & (gp["prediction"] <= 4.0)),
        ("High (ln(MPs) > 4.0)", gp["prediction"] > 4.0),
        ("Global Extreme (>=99th percentile)", gp["MPs"] >= p99),
        ("All Mapped Lakes", pd.Series(True, index=gp.index)),
    ]
    tier_rows = []
    n_total = len(gp)
    for label, mask in tiers:
        vals = gp.loc[mask, "MPs"]
        tier_rows.append({
            "abundance_tier": label,
            "n_lakes": int(mask.sum()),
            "share_pct": float(100.0 * mask.sum() / n_total),
            "min_mp": float(vals.min()),
            "median_mp": float(vals.median()),
            "mean_mp": float(vals.mean()),
            "geom_mean_mp": float(np.exp(np.log(vals).mean())),
            "max_mp": float(vals.max()),
        })
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(output_dir / "global_prediction_tiers.csv", index=False)

    mode_df = pd.DataFrame()
    if "cluster" in gp.columns:
        counts = gp["cluster"].value_counts().sort_index()
        mode_df = pd.DataFrame({
            "cluster_id": counts.index.astype(int),
            "pollution_mode": [POLLUTION_MODE_LABELS.get(int(c), str(c)) for c in counts.index],
            "n_lakes": counts.values.astype(int),
            "share_pct": 100.0 * counts.values / n_total,
        })
        mode_df.to_csv(output_dir / "pollution_mode_counts.csv", index=False)

    stock_particles = float((gp["MPs"] * gp["Lake_area"] * 1e6 * SURFACE_LAYER_DEPTH_M).sum())
    summary = {
        "n_mapped_lakes": int(n_total),
        "p99_threshold_items_m3": p99,
        "mean_mp_items_m3": float(gp["MPs"].mean()),
        "median_mp_items_m3": float(gp["MPs"].median()),
        "surface_reservoir_nominal_5m_particles": stock_particles,
    }
    return tier_df, mode_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, or summarize the lake microplastic random-forest model.")
    parser.add_argument("--train-csv", type=Path, default=None, help="Training CSV with 22 predictors and ln target.")
    parser.add_argument("--predict-csv", type=Path, default=None, help="Optional lake covariate CSV for prediction.")
    parser.add_argument("--summarize-archived", type=Path, default=None, help="Archived global_predictions.csv.gz to summarize.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "global_modeling")
    parser.add_argument("--n-splits", type=int, default=10)
    args = parser.parse_args()

    if args.train_csv is None and args.summarize_archived is None:
        parser.error("Provide --train-csv to fit the model or --summarize-archived to summarize archived predictions.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_archived is not None:
        tier_df, mode_df, summary = summarize_archived_predictions(args.summarize_archived, args.output_dir)
        print(tier_df.to_string(index=False))
        if not mode_df.empty:
            print("\n" + mode_df.to_string(index=False))
        print(f"\nNominal 5-m reservoir: {summary['surface_reservoir_nominal_5m_particles']:.3e} particles across {summary['n_mapped_lakes']:,} lakes")
        if args.train_csv is None:
            return

    df = pd.read_csv(args.train_csv).dropna(subset=[TARGET_VARIABLE])
    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_VARIABLE].astype(float)

    cv_df = evaluate_holdout(X, y, n_splits=args.n_splits)
    cv_df.to_csv(args.output_dir / "holdout_cv_metrics.csv", index=False)

    model, medians = fit_full_model(X, y)
    imp_df = pd.DataFrame({
        "feature": MODEL_FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    imp_df.to_csv(args.output_dir / "feature_importance.csv", index=False)

    print(f"Samples: {len(X)}, Mean holdout R2: {cv_df['r2'].mean():.4f}, Mean r: {cv_df['pearson_r'].mean():.4f}")

    if args.predict_csv is not None:
        feat_df = pd.read_csv(args.predict_csv)
        pred_df = predict_lakes(model, medians, feat_df)
        pred_df.to_csv(args.output_dir / "lake_predictions.csv.gz", index=False, compression="gzip")
        if "surface_particles_nominal_5m" in pred_df.columns:
            print(f"Predicted lakes: {len(pred_df):,}, Nominal 5-m stock: {pred_df['surface_particles_nominal_5m'].sum():.3e}")


if __name__ == "__main__":
    main()
