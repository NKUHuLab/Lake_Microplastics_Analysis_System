"""Document-balanced Monte Carlo pathway attribution (10,000 draws; Fig. 1a inset, Extended Data Fig. 2)."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "pathway_attribution"

ENDPOINT_STREAM = {
    "Atmospheric_flux": "Atmospheric",
    "Atmospheric_areal_observation": "Atmospheric",
    "Air_concentration": "Atmospheric",
    "Tire_emission": "Tire",
    "Brake_emission": "Brake",
    "Road_emission": "Road",
    "Fishery_release": "Fishery",
    "Hydrological_effluent": "Hydrological",
    "Hydrological_influent": "Hydrological",
    "Hydrological_water_observation": "Hydrological",
    "Hydrological_transmission": "Hydrological",
    "Urban_water_observation": "Urban",
    "Urban_transmission": "Urban",
    "Agricultural_flux": "Agricultural",
    "Agricultural_soil_observation": "Agricultural",
    "Textile_release": "Textile",
    "Textile_transmission": "Textile",
    "Mismanaged_release": "Mismanaged",
    "Production_flow": "Production",
    "Watershed_transport": "Transport",
    "Transport_transmission": "Transport",
}


def sample_stream_factors(inputs: pd.DataFrame, n_draws: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Sample document- and stratum-balanced relative multipliers per pathway stream."""
    frame = inputs.copy()
    frame["stream"] = frame["endpoint"].map(ENDPOINT_STREAM)
    if frame["stream"].isna().any() or not frame["lo"].gt(0).all():
        raise ValueError("Invalid stream mapping or non-positive lower bound in numeric_inputs.csv")

    factors = {}
    for stream, data in frame.groupby("stream", sort=True):
        studies = sorted(data["study_id"].unique())
        chosen_studies = rng.choice(studies, n_draws)
        sampled = np.ones(n_draws, dtype=float)
        for study in studies:
            positions = np.flatnonzero(chosen_studies == study)
            sd = data[data["study_id"].eq(study)]
            strata = sorted(sd["stratum"].unique())
            selected = rng.choice(strata, len(positions))
            for stratum in strata:
                pos = positions[selected == stratum]
                records = sd[sd["stratum"].eq(stratum)]
                chosen = records.iloc[rng.integers(0, len(records), len(pos))]
                values = np.exp(rng.uniform(np.log(chosen["lo"].to_numpy()), np.log(chosen["hi"].to_numpy())))
                internal = values / chosen["within_study_reference"].to_numpy()
                external = chosen["within_study_reference"].to_numpy() / chosen["common_reference"].to_numpy()
                sampled[pos] = internal * external
        factors[stream] = sampled
    return factors


def summarize_draws(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, 95% interval, width, and 20-block MCSE for each column."""
    rows = []
    for term in frame.columns:
        x = frame[term].to_numpy(dtype=float)
        lo, med, hi = np.quantile(x, [0.025, 0.5, 0.975])
        block = np.array([np.quantile(v, [0.025, 0.5, 0.975]) for v in np.array_split(x, 20)])
        se = block.std(axis=0, ddof=1) / np.sqrt(20)
        rows.append({
            "term": term,
            "mean": float(x.mean()),
            "median": float(med),
            "lower": float(lo),
            "upper": float(hi),
            "width": float(hi - lo),
            "mcse_lower": float(se[0]),
            "mcse_median": float(se[1]),
            "mcse_upper": float(se[2]),
        })
    return pd.DataFrame(rows)


def compute_joint_diagnostics(groups: pd.DataFrame) -> dict:
    """Compute joint watershed-hydrology correlation metrics (Extended Data Fig. 2c)."""
    tw = groups["Total_Watershed"]
    hy = groups["Hydrological"]
    return {
        "n_draws": int(len(groups)),
        "pearson_r_watershed_hydrological": float(tw.corr(hy)),
        "spearman_rho_watershed_hydrological": float(tw.rank().corr(hy.rank())),
        "fishery_median_share_pct": float(groups["Fishery"].median()),
        "median_fishery_fraction_of_watershed": float((groups["Fishery"] / tw).median()),
    }


def summarize_archived_draws(input_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Recompute summary statistics and joint diagnostics from archived group_draws.csv.gz."""
    output_dir.mkdir(parents=True, exist_ok=True)
    draws = pd.read_csv(input_dir / "group_draws.csv.gz")
    summary = summarize_draws(draws)
    diag = compute_joint_diagnostics(draws)
    summary.to_csv(output_dir / "archived_group_summary_recomputed.csv", index=False)
    (output_dir / "archived_joint_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return summary, diag


def run_attribution(
    input_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Generate a new set of pathway draws from the literature inputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((input_dir / "model_config.json").read_text(encoding="utf-8"))
    admitted = pd.read_csv(input_dir / "numeric_inputs.csv").fillna("")
    streams_mapped = admitted["endpoint"].map(ENDPOINT_STREAM)
    inputs = admitted[streams_mapped.isin(cfg["stream_features"])].copy()

    n_draws = int(cfg["draws"])
    run_seed = int(cfg["seed"]) if seed is None else int(seed)
    rng = np.random.default_rng(run_seed)
    streams = sample_stream_factors(inputs, n_draws, rng)

    weights_df = pd.read_csv(input_dir / "feature_method_weights.csv").set_index("feature")
    weights = weights_df.mean(axis=1)
    components = cfg["components"]
    centers = cfg["centers"]
    base = pd.Series({
        f: centers[k] * weights[f] / weights[fs].sum()
        for k, fs in components.items()
        for f in fs
    })

    # The fishery multiplier is fixed at 1 because the admissible inputs contain
    # no direct release stream. Its normalized share varies with the other streams.
    factors = pd.DataFrame(1.0, index=range(n_draws), columns=base.index)
    for stream, columns in cfg["stream_features"].items():
        if stream in streams:
            factors.loc[:, columns] *= np.repeat(streams[stream][:, None], len(columns), axis=1)

    feature_raw = factors.mul(base, axis=1)
    other = rng.uniform(*cfg["other_range"], n_draws)

    denominator = feature_raw.sum(axis=1) + other
    features = feature_raw.div(denominator, axis=0) * 100.0
    groups = pd.DataFrame({k: features[fs].sum(axis=1) for k, fs in components.items()})
    groups["F_other"] = 100.0 * other / denominator
    groups["Total_Watershed"] = groups["WS_nonfish"] + groups["Fishery"]

    summary = summarize_draws(groups)
    diag = compute_joint_diagnostics(groups)
    ws_features = components["WS_nonfish"] + components["Fishery"]
    rank_counts = features[ws_features].idxmax(axis=1).value_counts()
    diag["fishery_rank1_watershed_pct"] = float(100.0 * rank_counts.get("fish_gdp_sqkm", 0) / n_draws)

    groups.to_csv(output_dir / "group_draws.csv.gz", index=False, compression="gzip")
    summary.to_csv(output_dir / "group_summary.csv", index=False)
    (output_dir / "joint_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return groups, summary, diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or verify 10,000-draw pathway attribution Monte Carlo.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed in model_config.json.")
    parser.add_argument("--summarize-archived", action="store_true", help="Summarize archived group_draws.csv.gz.")
    args = parser.parse_args()

    if args.summarize_archived:
        summary, diag = summarize_archived_draws(args.input_dir, args.output_dir)
        print(summary[["term", "median", "lower", "upper", "mcse_median"]].to_string(index=False))
        print(f"Watershed-Hydrological Pearson r = {diag['pearson_r_watershed_hydrological']:.4f}")
        return

    _, summary, diag = run_attribution(args.input_dir, args.output_dir, seed=args.seed)
    print(summary[["term", "median", "lower", "upper", "mcse_median"]].to_string(index=False))
    print(f"Fishery rank-1 share within watershed features: {diag['fishery_rank1_watershed_pct']:.2f}%")


if __name__ == "__main__":
    main()
