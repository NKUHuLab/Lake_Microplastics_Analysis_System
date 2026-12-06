"""OpenStreetMap aquaculture facility proximity validation against fishery GDP density."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "osm_proxy"


def summarize_global_osm(osm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute global summary metrics for 25-km OSM aquaculture proximity."""
    counts = osm_df["OSM_direct_count_25km"]
    near = osm_df["OSM_direct_nearest_km"]
    return pd.DataFrame([{
        "n_lakes": int(len(osm_df)),
        "lakes_with_facility_25km": int((counts > 0).sum()),
        "share_with_facility_pct": float((counts > 0).mean() * 100.0),
        "mean_count_25km": float(counts.mean()),
        "max_count_25km": int(counts.max()),
        "median_nearest_km_nonzero": float(near[counts > 0].median()) if (counts > 0).any() else np.nan,
    }])


def summarize_osm_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize extracted global Tier-1 OSM aquaculture facilities by region."""
    counts = features_df["region"].value_counts()
    return pd.DataFrame({
        "region": counts.index,
        "n_features": counts.values.astype(int),
        "share_pct": 100.0 * counts.values / len(features_df),
    })


def study_clustered_bootstrap(df: pd.DataFrame, x_col: str, y_col: str, study_col: str, n_boot: int = 1000, seed: int = 42) -> dict:
    """Compute Pearson and Spearman correlations with study-clustered bootstrap 95% CIs."""
    valid = df[[x_col, y_col, study_col]].dropna()
    x = np.log1p(valid[x_col].to_numpy())
    y = np.log1p(valid[y_col].to_numpy())
    r_obs = float(pearsonr(x, y).statistic)
    rho_obs = float(spearmanr(x, y).statistic)

    studies = valid[study_col].unique()
    groups = {s: valid[valid[study_col] == s] for s in studies}
    rng = np.random.default_rng(seed)
    r_boot, rho_boot = [], []
    for _ in range(n_boot):
        drawn = rng.choice(studies, size=len(studies), replace=True)
        sample = pd.concat([groups[s] for s in drawn], ignore_index=True)
        xb = np.log1p(sample[x_col].to_numpy())
        yb = np.log1p(sample[y_col].to_numpy())
        if np.std(xb) > 0 and np.std(yb) > 0:
            r_boot.append(pearsonr(xb, yb).statistic)
            rho_boot.append(spearmanr(xb, yb).statistic)
    return {
        "n_obs": int(len(valid)),
        "n_studies": int(len(studies)),
        "pearson_r": r_obs,
        "pearson_ci_low": float(np.percentile(r_boot, 2.5)),
        "pearson_ci_high": float(np.percentile(r_boot, 97.5)),
        "spearman_rho": rho_obs,
        "spearman_ci_low": float(np.percentile(rho_boot, 2.5)),
        "spearman_ci_high": float(np.percentile(rho_boot, 97.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize global OSM aquaculture proximity proxy and extracted features.")
    parser.add_argument("--osm-csv", type=Path, required=True, help="Per-lake global_lakes_osm_aquaculture_proxy.csv.gz.")
    parser.add_argument("--features-csv", type=Path, default=None, help="Optional osm_aquaculture_features_global.csv.gz.")
    parser.add_argument("--matched-csv", type=Path, default=None, help="Optional site-level CSV for study-clustered bootstrap.")
    parser.add_argument("--x-col", type=str, default="fish_gdp_sqkm")
    parser.add_argument("--y-col", type=str, default="OSM_direct_count_25km")
    parser.add_argument("--study-col", type=str, default="Reference")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    osm_df = pd.read_csv(args.osm_csv)
    summary = summarize_global_osm(osm_df)
    summary.to_csv(args.output_dir / "global_osm_proxy_summary.csv", index=False)
    print(summary.to_string(index=False))

    if args.features_csv is not None:
        feat_df = pd.read_csv(args.features_csv)
        reg_tbl = summarize_osm_features(feat_df)
        reg_tbl.to_csv(args.output_dir / "osm_features_by_region.csv", index=False)
        print("\n" + reg_tbl.to_string(index=False))

    if args.matched_csv is not None:
        matched_df = pd.read_csv(args.matched_csv)
        boot = study_clustered_bootstrap(matched_df, args.x_col, args.y_col, args.study_col)
        pd.DataFrame([boot]).to_csv(args.output_dir / "osm_study_clustered_bootstrap.csv", index=False)
        print(f"\nBootstrap r = {boot['pearson_r']:.3f} ({boot['pearson_ci_low']:.3f}-{boot['pearson_ci_high']:.3f}), rho = {boot['spearman_rho']:.3f}")


if __name__ == "__main__":
    main()
