"""Freshwater species potential exposure metrics (BVI, ACR, CNEI) and Fig. 4a-e summaries.

Note on abundance scale:
    In `lakes_risk_metrics_final.csv.gz`, `mp_abundance` is stored on the natural-log
    scale (`ln(items m-3)`). Lakes with modeled concentration < 1 item m-3 (2,138 lakes)
    have `mp_abundance < 0` and negative raw `ACR` and `CNEI` values; unmatched lakes
    (`mp_matched = 0`, 173,812 lakes) have `NA`. Global exposure summaries in Fig. 4a-e
    aggregate positive-exposure lakes (`ACR > 0` or `CNEI > 0`).
"""

import argparse
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "species_exposure"

IUCN_CATEGORIES = ["CR", "EN", "VU", "NT"]
BREEDING_SEASON_CODE = 2
BREEDING_BVI_WEIGHT = 1.5
DEFAULT_BVI_WEIGHT = 1.0
RICHNESS_BIN_EDGES = [0, 3, 4, 5, 7, 8, 9, 50]
RICHNESS_BIN_LABELS = ["1-3", "3-4", "4-5", "5-7", "7-8", "8-9", "9-50"]


def calculate_bvi(seasonal: pd.Series) -> pd.Series:
    """Assign Behavioral Vulnerability Index (BVI): 1.5 for breeding range (SEASONAL == 2), else 1.0."""
    return pd.Series(
        np.where(pd.to_numeric(seasonal, errors="coerce") == BREEDING_SEASON_CODE, BREEDING_BVI_WEIGHT, DEFAULT_BVI_WEIGHT),
        index=seasonal.index,
        dtype=float,
    )


def summarize_lake_exposure(risk_df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce Fig. 4a-d global ACR and CNEI distributions across matched lakes."""
    if "mp_matched" in risk_df.columns:
        matched = risk_df[risk_df["mp_matched"] == 1]
    else:
        matched = risk_df.dropna(subset=["mp_abundance"])

    rows = []
    for cat in IUCN_CATEGORIES:
        acr = matched[f"ACR_{cat}"].dropna()
        cnei = matched[f"CNEI_{cat}"].dropna()
        pos_acr = acr[acr > 0]
        pos_cnei = cnei[cnei > 0]
        rows.append({
            "iucn_category": cat,
            "n_total_lakes": int(len(risk_df)),
            "n_mp_matched_lakes": int(len(matched)),
            "n_positive_acr": int(len(pos_acr)),
            "n_negative_acr": int((acr < 0).sum()),
            "sum_positive_acr": float(pos_acr.sum()),
            "mean_positive_acr": float(pos_acr.mean()),
            "median_positive_acr": float(pos_acr.median()),
            "max_positive_acr": float(pos_acr.max()),
            "mean_positive_cnei": float(pos_cnei.mean()) if len(pos_cnei) > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_cnei_richness_trends(risk_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce Fig. 4e binned CNEI medians and OLS richness trend statistics."""
    if "mp_matched" in risk_df.columns:
        matched = risk_df[risk_df["mp_matched"] == 1]
    else:
        matched = risk_df.dropna(subset=["mp_abundance"])

    box_rows = []
    trend_rows = []
    for cat in IUCN_CATEGORIES:
        sp_col = f"species_count_{cat}"
        cnei_col = f"CNEI_{cat}"
        sub = matched[(matched[sp_col] > 0) & (matched[cnei_col] > 0)].copy()
        bins = pd.cut(sub[sp_col], bins=RICHNESS_BIN_EDGES, labels=RICHNESS_BIN_LABELS, right=True)
        medians = []
        for idx, label in enumerate(RICHNESS_BIN_LABELS):
            vals = sub.loc[bins == label, cnei_col].to_numpy(dtype=float)
            med = float(np.median(vals)) if len(vals) > 0 else np.nan
            medians.append(med)
            qs = np.percentile(vals, [5, 25, 75, 95]) if len(vals) > 0 else [np.nan] * 4
            box_rows.append({
                "iucn_category": cat,
                "species_count_bin": label,
                "bin_index": idx,
                "n_lakes": int(len(vals)),
                "min": float(vals.min()) if len(vals) > 0 else np.nan,
                "p05": float(qs[0]),
                "q25": float(qs[1]),
                "median": med,
                "q75": float(qs[2]),
                "p95": float(qs[3]),
                "max": float(vals.max()) if len(vals) > 0 else np.nan,
                "mean": float(vals.mean()) if len(vals) > 0 else np.nan,
            })
        valid_x = np.arange(len(RICHNESS_BIN_LABELS), dtype=float)[np.isfinite(medians)]
        valid_y = np.asarray(medians, dtype=float)[np.isfinite(medians)]
        lr = stats.linregress(valid_x, valid_y)
        trend_rows.append({
            "iucn_category": cat,
            "n_bins": int(len(valid_x)),
            "ols_slope": float(lr.slope),
            "ols_intercept": float(lr.intercept),
            "r_squared": float(lr.rvalue ** 2),
            "p_value_two_sided": float(lr.pvalue),
            "slope_stderr": float(lr.stderr),
        })
    return pd.DataFrame(box_rows), pd.DataFrame(trend_rows)


def compute_category_exposure(lakes_gdf: gpd.GeoDataFrame, iucn_shp: Path, category: str) -> pd.DataFrame:
    """Intersect lake polygons with an IUCN category range layer obtained from iucnredlist.org.

    Computes lake-level `species_count_{category}`, `ACR_{category}`, and `CNEI_{category}`
    using `BVI = 1.5` for breeding polygons (`SEASONAL == 2`) and `1.0` otherwise:
        ACR  = sum_i (BVI_i * mp_abundance)
        CNEI = ACR / species_count
    """
    species_gdf = gpd.read_file(iucn_shp)
    if lakes_gdf.crs != species_gdf.crs:
        species_gdf = species_gdf.to_crs(lakes_gdf.crs)

    sp_cols = ["id_no", "geometry"]
    if "SEASONAL" in species_gdf.columns:
        sp_cols.insert(1, "SEASONAL")
    elif "seasonal" in species_gdf.columns:
        species_gdf = species_gdf.rename(columns={"seasonal": "SEASONAL"})
        sp_cols.insert(1, "SEASONAL")

    joined = gpd.sjoin(
        lakes_gdf[["hylak_id", "mp_abundance", "geometry"]],
        species_gdf[sp_cols],
        how="inner",
        predicate="intersects",
    )
    if "SEASONAL" in joined.columns:
        joined["bvi"] = calculate_bvi(joined["SEASONAL"])
    else:
        joined["bvi"] = DEFAULT_BVI_WEIGHT

    per_species = (
        joined.groupby(["hylak_id", "id_no"], as_index=False)
        .agg(bvi=("bvi", "max"), mp_abundance=("mp_abundance", "first"))
    )
    per_species["weighted_exposure"] = per_species["bvi"] * per_species["mp_abundance"]

    agg = (
        per_species.groupby("hylak_id", as_index=False)
        .agg(
            species_count=("id_no", "nunique"),
            acr=("weighted_exposure", "sum"),
        )
    )
    agg["cnei"] = agg["acr"] / agg["species_count"]
    return agg.rename(
        columns={
            "species_count": f"species_count_{category}",
            "acr": f"ACR_{category}",
            "cnei": f"CNEI_{category}",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize lake-level threatened species exposure metrics (Fig. 4a-e).")
    parser.add_argument("--risk-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    risk_df = pd.read_csv(args.risk_csv)
    summary = summarize_lake_exposure(risk_df)
    boxes, trends = summarize_cnei_richness_trends(risk_df)

    summary.to_csv(args.output_dir / "global_acr_summary.csv", index=False)
    boxes.to_csv(args.output_dir / "cnei_richness_boxplots.csv", index=False)
    trends.to_csv(args.output_dir / "cnei_richness_ols_trends.csv", index=False)

    print("Fig. 4a-d Global ACR Summary:")
    print(summary.to_string(index=False))
    print("\nFig. 4e CNEI vs Species Richness OLS Trends:")
    print(trends.to_string(index=False))


if __name__ == "__main__":
    main()
