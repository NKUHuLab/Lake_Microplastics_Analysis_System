"""Check study data and selected results against the archived tables."""

import argparse
import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPO_ROOT / "code" / "01_global_modeling"))
sys.path.insert(0, str(REPO_ROOT / "code" / "02_pathway_attribution"))
sys.path.insert(0, str(REPO_ROOT / "code" / "03_hydrology_dynamics"))
sys.path.insert(0, str(REPO_ROOT / "code" / "04_fishery_association"))
sys.path.insert(0, str(REPO_ROOT / "code" / "05_species_exposure_biota"))
sys.path.insert(0, str(REPO_ROOT / "code" / "06_mitigation_optimization"))

from train_and_predict_rf import summarize_archived_predictions
from extrapolation_and_uncertainty import summarize_archived_uncertainty
from run_pathway_monte_carlo import run_attribution, summarize_archived_draws
from hydrology_glm_gam import run_fig2b_gam_from_source_data
from two_box_model import run_amplification_ensemble
from osm_proxy_validation import summarize_global_osm, summarize_osm_features
from species_exposure_metrics import summarize_cnei_richness_trends, summarize_lake_exposure
from mitigation_summary_stats import summarize_mitigation


def parse_min_cutoff_um(val) -> float:
    """Extract minimum effective sampling or filtration cutoff in micrometres."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() in ("na", "nan", "none"):
        return np.nan
    matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?\s*)?(μm|µm|um|mm)(?![A-Za-z])",
        s,
        flags=re.IGNORECASE,
    )
    if matches:
        vals = []
        for num_str, unit in matches:
            num = float(num_str)
            if unit.lower() == "mm":
                num *= 1000.0
            vals.append(num)
        return min(vals)
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def check_synthesis_tables(data_dir: Path, out_dir: Path) -> dict:
    """Count records and studies, and summarize the four water sampling cutoffs."""
    water = pd.read_csv(data_dir / "synthesis" / "lake_water_microplastics_synthesis.csv")
    biota = pd.read_csv(data_dir / "synthesis" / "freshwater_biota_microplastics_synthesis.csv")

    cutoffs = water["Mesh Size"].map(parse_min_cutoff_um)
    mp_vals = pd.to_numeric(water["MPs"], errors="coerce")

    tiers = [
        ("<=5 um", cutoffs <= 5.0),
        (">5-50 um", (cutoffs > 5.0) & (cutoffs <= 50.0)),
        (">50-<250 um", (cutoffs > 50.0) & (cutoffs < 250.0)),
        ("250-500 um", cutoffs >= 250.0),
    ]
    tier_rows = []
    for label, mask in tiers:
        pos = mp_vals[mask & (mp_vals > 0)]
        tier_rows.append({
            "cutoff_tier": label,
            "n_records": int(mask.sum()),
            "n_studies": int(water.loc[mask, "Reference"].nunique()),
            "pos_geom_mean_items_m3": float(np.exp(np.log(pos).mean())) if len(pos) > 0 else np.nan,
            "pos_median_items_m3": float(pos.median()) if len(pos) > 0 else np.nan,
        })
    pd.DataFrame(tier_rows).to_csv(out_dir / "water_size_cutoff_tiers.csv", index=False)

    return {
        "water_records": int(len(water)),
        "water_studies": int(water["Reference"].nunique()),
        "water_non_detects": int((mp_vals == 0).sum()),
        "water_cutoff_range_um": [float(cutoffs.min()), float(cutoffs.max())],
        "water_cutoff_iqr_um": [float(cutoffs.quantile(0.25)), float(cutoffs.quantile(0.75))],
        "water_cutoff_median_um": float(cutoffs.median()),
        "biota_records": int(len(biota)),
        "biota_studies": int(biota["Reference"].nunique()),
        "biota_samples_replicates": int(biota["Samples_and_Replicate"].sum()),
        "size_tiers": tier_rows,
    }


def check_fao_fishery_ols(data_dir: Path, out_dir: Path) -> dict:
    """Fit the country-level OLS regressions in Fig. 3a–b."""
    fao = pd.read_csv(data_dir / "module_inputs" / "fao_country_fishery_163.csv")
    rows = []
    for label, col in [
        ("Inland_Aquaculture", "Total_Inland_Aquaculture"),
        ("Inland_Capture", "Total_Inland_Capture"),
    ]:
        x = np.log10(fao[col] / fao["Lake_area"] + 1.0)
        y = fao["log_Mean_MP_Prediction"]
        mask = np.isfinite(x) & np.isfinite(y)
        lr = stats.linregress(x[mask], y[mask])
        rows.append({
            "sector": label,
            "n_countries": int(mask.sum()),
            "ols_intercept": float(lr.intercept),
            "ols_slope": float(lr.slope),
            "ols_r2": float(lr.rvalue ** 2),
            "ols_p_value": float(lr.pvalue),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig3ab_fao_ols_summary.csv", index=False)
    return {r["sector"]: r for r in rows}


def cross_check_source_data(source_data_dir: Path, data_dir: Path, out_dir: Path, results: dict) -> dict:
    """Cross-check reproduced metrics directly against the paper's Source Data workbooks."""
    checks = {}

    f1_tiers = pd.read_excel(source_data_dir / "Source_Data_Fig1.xlsx", sheet_name="Fig1A_Global_Tier_Summary")
    all_row = f1_tiers[f1_tiers["Abundance_Tier"].str.startswith("All Mapped")].iloc[0]
    checks["Fig1A_mean_mp_diff"] = abs(results["global_predictions"]["mean_mp_items_m3"] - float(all_row["Mean_MP_items_m3"]))

    ed1_cls = pd.read_excel(source_data_dir / "Source_Data_Extended_Data_Fig1.xlsx", sheet_name="ED1ABC_Reliability_Classes")
    ed1_high = int(ed1_cls.loc[ed1_cls["Reliability_Class"] == "High", "N_Lakes"].iloc[0])
    checks["ED1_high_reliability_count_match"] = bool(results["uncertainty"]["high_reliability_lakes"] == ed1_high)

    ed2_sum = pd.read_excel(source_data_dir / "Source_Data_Extended_Data_Fig2.xlsx", sheet_name="ED2_Full_10k_Summary")
    ed2_fish = float(ed2_sum.loc[ed2_sum["term"] == "Fishery", "median"].iloc[0])
    checks["ED2_archived_fishery_median_diff"] = abs(results["pathway_mc"]["archived_medians_pct"]["Fishery"] - ed2_fish)

    ed3_lit = pd.read_excel(source_data_dir / "Source_Data_Extended_Data_Fig3.xlsx", sheet_name="ED3B_Literature_Parameters")
    box_csv = pd.read_csv(data_dir / "module_inputs" / "box_model_parameters.csv")
    expected_counts = {"Settling": 184, "Hydrology": 75, "Biofouling": 57, "Resuspension": 19}
    checks["ED3B_335_counts_match"] = all(
        len(table) == 335 and table["Parameter_Category"].value_counts().to_dict() == expected_counts
        for table in (ed3_lit, box_csv)
    )

    ed3_fan = pd.read_excel(source_data_dir / "Source_Data_Extended_Data_Fig3.xlsx", sheet_name="ED3E_RT_Amplification_Fan")
    idx_446 = int(np.argmin(np.abs(ed3_fan["RT_days"].to_numpy() - 446.1)))
    sd_446 = float(ed3_fan.iloc[idx_446]["Amplification_Median"])
    checks["ED3E_rt446_median_diff"] = abs(results["two_box_model"]["rt_446d_median_exact"] - sd_446)

    f2_path = source_data_dir / "Source_Data_Fig2.xlsx"
    rep_gam = run_fig2b_gam_from_source_data(f2_path, out_dir / "hydrology")
    sd_gam = pd.read_excel(f2_path, sheet_name="Fig2B_GAM_Fitted_Curves")
    m_gam = sd_gam.merge(
        rep_gam,
        on=["Moderator", "Predictor", "Tertile_Group", "Grid_Index"],
        suffixes=("_sd", "_rep"),
        validate="one_to_one",
    )
    checks["Fig2B_gam_points_matched"] = int(len(m_gam))
    checks["Fig2B_gam_max_fit_diff"] = float(
        (m_gam["GAM_Fitted_ln_MP_sd"] - m_gam["GAM_Fitted_ln_MP_rep"]).abs().max()
    )
    fig2b_ok = len(m_gam) == len(sd_gam) == len(rep_gam) == 2880 and checks["Fig2B_gam_max_fit_diff"] < 1e-10

    f3_stats = pd.read_excel(source_data_dir / "Source_Data_Fig3.xlsx", sheet_name="Fig3AB_Model_Stats")
    sd_aqua_slope = float(f3_stats.loc[f3_stats["Panel"] == "Fig3A_Inland_Aquaculture", "OLS_slope"].iloc[0])
    checks["Fig3A_aquaculture_slope_diff"] = abs(results["fao_fishery"]["Inland_Aquaculture"]["ols_slope"] - sd_aqua_slope)

    f4_trends = pd.read_excel(source_data_dir / "Source_Data_Fig4.xlsx", sheet_name="Fig4E_CNEI_OLS_Trends")
    sd_cr_p = float(f4_trends.loc[f4_trends["IUCN_Category"] == "CR", "P_value_two_sided"].iloc[0])
    checks["Fig4E_CR_p_value_diff"] = abs(results["species_exposure"]["cnei_ols_p_values"]["CR"] - sd_cr_p)

    f5_sum = pd.read_excel(source_data_dir / "Source_Data_Fig5.xlsx", sheet_name="Fig5A_Global_Reduction_Summary")
    sd_mean_red = float(f5_sum["Mean_Abs_Reduction_items_m3"].iloc[0])
    checks["Fig5A_mean_reduction_diff"] = abs(results["mitigation"]["mean_abs_reduction_items_m3"] - sd_mean_red)

    checks["all_source_data_checks_passed"] = bool(
        checks["Fig1A_mean_mp_diff"] < 1e-5
        and checks["ED1_high_reliability_count_match"]
        and checks["ED2_archived_fishery_median_diff"] < 1e-5
        and checks["ED3B_335_counts_match"]
        and checks["ED3E_rt446_median_diff"] < 1e-10
        and fig2b_ok
        and checks["Fig3A_aquaculture_slope_diff"] < 1e-5
        and checks["Fig4E_CR_p_value_diff"] < 1e-5
        and checks["Fig5A_mean_reduction_diff"] < 1e-5
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to the extracted Zenodo data/ directory.")
    parser.add_argument("--source-data-dir", type=Path, default=None, help="Optional path to the 12 Source Data workbooks.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/verification"))
    args = parser.parse_args()

    data_dir = args.data_dir
    if not (data_dir / "synthesis" / "lake_water_microplastics_synthesis.csv").is_file():
        parser.error(f"Expected synthesis/ under {data_dir}. Point --data-dir to the Zenodo data/ directory.")

    sd_dir = args.source_data_dir
    if sd_dir is None and (data_dir.parent / "source_data" / "Source_Data_Fig1.xlsx").is_file():
        sd_dir = data_dir.parent / "source_data"
    if sd_dir is not None and not (sd_dir / "Source_Data_Fig1.xlsx").is_file():
        parser.error(f"Source_Data_Fig1.xlsx was not found in {sd_dir}.")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = {}

    report["synthesis"] = check_synthesis_tables(data_dir, out_dir)

    _, _, gp_sum = summarize_archived_predictions(data_dir / "spatial_outputs" / "global_predictions.csv.gz", out_dir / "global_modeling")
    report["global_predictions"] = gp_sum

    _, unc_cls = summarize_archived_uncertainty(data_dir / "spatial_outputs" / "per_lake_novelty_uncertainty.csv.gz", out_dir / "uncertainty")
    report["uncertainty"] = {
        "high_reliability_lakes": int(unc_cls.loc[unc_cls["reliability_class"] == "High", "n_lakes"].iloc[0]),
        "moderate_reliability_lakes": int(unc_cls.loc[unc_cls["reliability_class"] == "Moderate", "n_lakes"].iloc[0]),
        "low_reliability_lakes": int(unc_cls.loc[unc_cls["reliability_class"] == "Low", "n_lakes"].iloc[0]),
    }

    pa_dir = data_dir / "module_inputs" / "pathway_attribution"
    arch_sum, arch_diag = summarize_archived_draws(pa_dir, out_dir / "pathway_attribution")
    _, fresh_sum, fresh_diag = run_attribution(pa_dir, out_dir / "pathway_attribution")
    report["pathway_mc"] = {
        "n_draws": 10000,
        "archived_medians_pct": {k: float(v) for k, v in zip(arch_sum["term"], arch_sum["median"])},
        "resampled_medians_pct": {k: float(v) for k, v in zip(fresh_sum["term"], fresh_sum["median"])},
        "fishery_rank1_watershed_pct": round(fresh_diag["fishery_rank1_watershed_pct"], 2),
        "archived_watershed_hydrology_r": round(arch_diag["pearson_r_watershed_hydrological"], 4),
    }

    tbm_df = run_amplification_ensemble(n_draws=1200, seed=42, output_dir=out_dir / "box_model")
    idx_446 = int(np.argmin(np.abs(tbm_df["rt_days"].to_numpy() - 446.1)))
    idx_1000 = int(np.argmin(np.abs(tbm_df["rt_days"].to_numpy() - 1000.0)))
    report["two_box_model"] = {
        "n_draws": 1200,
        "rt_446d_median_exact": float(tbm_df.iloc[idx_446]["median"]),
        "rt_446d_p05_p95": [round(float(tbm_df.iloc[idx_446]["q05"]), 3), round(float(tbm_df.iloc[idx_446]["q95"]), 3)],
        "rt_1000d_median": round(float(tbm_df.iloc[idx_1000]["median"]), 3),
    }

    report["fao_fishery"] = check_fao_fishery_ols(data_dir, out_dir)
    osm_lake = summarize_global_osm(pd.read_csv(data_dir / "spatial_outputs" / "global_lakes_osm_aquaculture_proxy.csv.gz"))
    osm_lake.to_csv(out_dir / "global_osm_proxy_summary.csv", index=False)
    osm_report = osm_lake.iloc[0].to_dict()
    feat_path = data_dir / "spatial_outputs" / "osm_aquaculture_features_global.csv.gz"
    if feat_path.is_file():
        feat_tbl = summarize_osm_features(pd.read_csv(feat_path))
        feat_tbl.to_csv(out_dir / "osm_features_by_region.csv", index=False)
        osm_report["n_global_osm_features"] = int(feat_tbl["n_features"].sum())
    report["osm_proxy"] = osm_report

    risk_df = pd.read_csv(data_dir / "spatial_outputs" / "lakes_risk_metrics_final.csv.gz")
    acr_tbl = summarize_lake_exposure(risk_df)
    cnei_boxes, cnei_trends = summarize_cnei_richness_trends(risk_df)
    (out_dir / "species_exposure").mkdir(parents=True, exist_ok=True)
    acr_tbl.to_csv(out_dir / "species_exposure" / "global_acr_summary.csv", index=False)
    cnei_boxes.to_csv(out_dir / "species_exposure" / "cnei_richness_boxplots.csv", index=False)
    cnei_trends.to_csv(out_dir / "species_exposure" / "cnei_richness_ols_trends.csv", index=False)
    report["species_exposure"] = {
        "positive_acr_totals": dict(zip(acr_tbl["iucn_category"], acr_tbl["sum_positive_acr"].round(2))),
        "cnei_ols_r2": dict(zip(cnei_trends["iucn_category"], cnei_trends["r_squared"].round(4))),
        "cnei_ols_p_values": dict(zip(cnei_trends["iucn_category"], cnei_trends["p_value_two_sided"].round(6))),
    }

    report["mitigation"] = summarize_mitigation(
        data_dir / "spatial_outputs" / "Ychange.csv.gz",
        data_dir / "spatial_outputs" / "lakes_with_partition_and_twrs.csv.gz",
        out_dir / "mitigation",
    )

    if sd_dir is not None:
        (out_dir / "hydrology").mkdir(parents=True, exist_ok=True)
        report["source_data_cross_check"] = cross_check_source_data(sd_dir, data_dir, out_dir, report)

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    summary_path = out_dir / "verification_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Verification summary")
    print(
        f"Water synthesis: {report['synthesis']['water_records']} records ({report['synthesis']['water_studies']} studies), "
        f"cutoff {report['synthesis']['water_cutoff_range_um'][0]}-{report['synthesis']['water_cutoff_range_um'][1]} um "
        f"(median {report['synthesis']['water_cutoff_median_um']} um, IQR {report['synthesis']['water_cutoff_iqr_um'][0]}-{report['synthesis']['water_cutoff_iqr_um'][1]} um)"
    )
    print(
        f"Biota synthesis: {report['synthesis']['biota_records']} records ({report['synthesis']['biota_studies']} studies, "
        f"{report['synthesis']['biota_samples_replicates']} samples or replicates)"
    )
    print(
        f"Global stock (nominal 5-m layer): {report['global_predictions']['surface_reservoir_nominal_5m_particles']:.3e} particles "
        f"across {report['global_predictions']['n_mapped_lakes']:,} lakes"
    )
    print(
        f"Mitigation potential: {report['mitigation']['total_reduction_particles_nominal_5m']:.3e} particles "
        f"({report['mitigation']['reduction_share_pct']:.1f}%), China WRRS = {report['mitigation']['china_wrrs']:.3e}"
    )
    print(
        f"Pathway MC (10,000 draws): Fishery median = {report['pathway_mc']['resampled_medians_pct']['Fishery']:.2f}% "
        f"(archived {report['pathway_mc']['archived_medians_pct']['Fishery']:.2f}%)"
    )
    print(
        f"Two-box model (1,200 draws): RT 446 d median = {report['two_box_model']['rt_446d_median_exact']:.2f}x, "
        f"RT 1,000 d = {report['two_box_model']['rt_1000d_median']:.2f}x"
    )
    print(f"Fig. 4e CNEI trend p-values: {report['species_exposure']['cnei_ols_p_values']}")
    if "source_data_cross_check" in report:
        print(f"Source Data cross-check passed: {report['source_data_cross_check']['all_source_data_checks_passed']}")
    print(f"Output: {summary_path}")
    if "source_data_cross_check" in report and not report["source_data_cross_check"]["all_source_data_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
