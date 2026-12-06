"""Summarize global technical reduction potential, WRRS, and intervention portfolios (Figs. 5-6, ED Fig. 6)."""

import argparse
import sqlite3
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "mitigation_summary"


def summarize_mitigation(ychange_path: Path, twrs_path: Path, output_dir: Path, portfolio_gpkg_zip: Path | None = None) -> dict:
    """Compute global stock reduction (nominal 5-m layer), regional/income breakdowns, WRRS, and optional Fig. 6a counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    yc = pd.read_csv(ychange_path)
    twrs = pd.read_csv(twrs_path)

    total_baseline_particles = float((yc["MPs_baseline"] * yc["Lake_area"] * 1e6 * 5.0).sum())
    total_reduction_particles = float(-yc["opt_MPs_count"].sum())
    lakes_change_lt_0 = int((yc["change"] < 0).sum())
    lakes_reduction_ge_0p01pct = int((yc["pct_change"] <= -0.01).sum())

    reg_summary = (
        yc.groupby("Region", as_index=False)
        .agg(
            n_lakes=("change", "size"),
            n_change_lt_0=("change", lambda s: int((s < 0).sum())),
            n_reduction_ge_0p01pct=("pct_change", lambda s: int((s <= -0.01).sum())),
            mean_abs_reduction=("change", lambda s: float((-s).mean())),
            mean_pct_change=("pct_change", "mean"),
            median_pct_change=("pct_change", "median"),
            stock_reduction_particles=("opt_MPs_count", lambda s: float((-s).sum())),
        )
    )
    inc_summary = (
        yc.groupby("income", as_index=False)
        .agg(
            n_lakes=("change", "size"),
            n_change_lt_0=("change", lambda s: int((s < 0).sum())),
            n_reduction_ge_0p01pct=("pct_change", lambda s: int((s <= -0.01).sum())),
            mean_abs_reduction=("change", lambda s: float((-s).mean())),
            mean_pct_change=("pct_change", "mean"),
            median_pct_change=("pct_change", "median"),
            stock_reduction_particles=("opt_MPs_count", lambda s: float((-s).sum())),
        )
    )

    valid_twrs = twrs.dropna(subset=["TWRS"])
    total_wrrs = float(valid_twrs["TWRS"].sum())
    wrrs_by_income = (
        valid_twrs.dropna(subset=["income"])
        .groupby("income", as_index=False)["TWRS"]
        .sum()
        .rename(columns={"TWRS": "total_wrrs"})
    )
    wrrs_by_income["share_pct"] = 100.0 * wrrs_by_income["total_wrrs"] / total_wrrs

    wrrs_by_region = (
        valid_twrs.dropna(subset=["Region"])
        .groupby("Region", as_index=False)["TWRS"]
        .sum()
        .rename(columns={"TWRS": "total_wrrs"})
    )
    wrrs_by_region["share_pct"] = 100.0 * wrrs_by_region["total_wrrs"] / total_wrrs

    reg_summary.to_csv(output_dir / "reduction_by_region.csv", index=False)
    inc_summary.to_csv(output_dir / "reduction_by_income.csv", index=False)
    wrrs_by_income.to_csv(output_dir / "wrrs_by_income.csv", index=False)
    wrrs_by_region.to_csv(output_dir / "wrrs_by_region.csv", index=False)

    result = {
        "n_lakes": int(len(yc)),
        "lakes_change_lt_0": lakes_change_lt_0,
        "lakes_reduction_ge_0p01pct": lakes_reduction_ge_0p01pct,
        "mean_baseline_mp_items_m3": float(yc["MPs_baseline"].mean()),
        "mean_optimized_mp_items_m3": float(yc["MPs_optimized"].mean()),
        "mean_abs_reduction_items_m3": float((-yc["change"]).mean()),
        "total_baseline_particles_nominal_5m": total_baseline_particles,
        "total_reduction_particles_nominal_5m": total_reduction_particles,
        "reduction_share_pct": float(100.0 * total_reduction_particles / total_baseline_particles),
        "total_wrrs": total_wrrs,
        "china_wrrs": float(wrrs_by_region.loc[wrrs_by_region["Region"] == "China", "total_wrrs"].iloc[0]),
    }

    if portfolio_gpkg_zip is not None and portfolio_gpkg_zip.exists():
        with tempfile.TemporaryDirectory() as td:
            if portfolio_gpkg_zip.suffix.lower() == ".zip":
                with zipfile.ZipFile(portfolio_gpkg_zip) as zf:
                    zf.extractall(td)
                gpkg_path = next(Path(td).glob("*.gpkg"))
            else:
                gpkg_path = portfolio_gpkg_zip
            con = sqlite3.connect(str(gpkg_path))
            tbl = con.execute("SELECT table_name FROM gpkg_contents LIMIT 1").fetchone()[0]
            rows = con.execute(
                f'SELECT cat_id, cat_name, COUNT(*) AS n FROM "{tbl}" GROUP BY cat_id, cat_name ORDER BY n DESC'
            ).fetchall()
            con.close()
        pf_df = pd.DataFrame(rows, columns=["cat_id", "cat_name", "n_polygons"])
        pf_df["share_all_pct"] = 100.0 * pf_df["n_polygons"] / pf_df["n_polygons"].sum()
        pf_df.to_csv(output_dir / "fig6a_portfolio_counts.csv", index=False)
        result["portfolio_categories"] = int(len(pf_df))
        result["portfolio_total_polygons"] = int(pf_df["n_polygons"].sum())

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize global lake microplastic mitigation outputs (Figs. 5-6).")
    parser.add_argument("--ychange-csv", type=Path, required=True)
    parser.add_argument("--twrs-csv", type=Path, required=True)
    parser.add_argument("--portfolio-gpkg", type=Path, default=None, help="Optional all8_categorized_summary.gpkg.zip.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    stats = summarize_mitigation(args.ychange_csv, args.twrs_csv, args.output_dir, args.portfolio_gpkg)
    for k, v in stats.items():
        print(f"{k}: {v:.4e}" if isinstance(v, float) else f"{k}: {v:,}")


if __name__ == "__main__":
    main()
