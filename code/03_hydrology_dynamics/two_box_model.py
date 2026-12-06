"""Two-box surface-water and active-sediment mass-balance model (Extended Data Fig. 3)."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "box_model"


def steady_state(
    rt_days: np.ndarray | float,
    source: float = 1.0,
    k_sed: float = 1.5e-3,
    k_resus: float = 3.5e-4,
    k_bur: float = 2.5e-4,
    depth_water_m: float = 10.0,
    depth_sed_m: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute steady-state water (Cw) and active-sediment (Cs) microplastic concentrations."""
    rt_arr = np.asarray(rt_days, dtype=float)
    k_flush = 1.0 / np.maximum(rt_arr, 1e-12)
    r_depth = depth_sed_m / depth_water_m
    a11 = -(k_flush + k_sed)
    a12 = k_resus * r_depth
    a21 = k_sed / r_depth
    a22 = -(k_resus + k_bur)
    det = a11 * a22 - a12 * a21
    cw = (-source * a22) / np.maximum(det, 1e-15)
    cs = (source * a21) / np.maximum(det, 1e-15)
    return cw, cs


def flux_budget(rt_days: np.ndarray | float, source: float = 1.0, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition steady-state loss fluxes into flushing, net sedimentation, and resuspension ratio."""
    cw, cs = steady_state(rt_days, source=source, **kwargs)
    rt_arr = np.asarray(rt_days, dtype=float)
    r_depth = kwargs.get("depth_sed_m", 0.10) / kwargs.get("depth_water_m", 10.0)
    k_flush = 1.0 / rt_arr
    k_sed = kwargs.get("k_sed", 1.5e-3)
    k_resus = kwargs.get("k_resus", 3.5e-4)
    flush = k_flush * cw
    settling = k_sed * cw
    resus = k_resus * r_depth * cs
    net_sed = np.maximum(settling - resus, 0.0)
    total_loss = np.maximum(flush + net_sed, 1e-12)
    return flush / total_loss, net_sed / total_loss, resus / np.maximum(source, 1e-12)


def run_amplification_ensemble(
    n_draws: int = 1200,
    seed: int = 42,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Summarize Cw(RT) / Cw(100 d) across 30–5,000 days (Extended Data Fig. 3e)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rt = np.logspace(np.log10(30.0), np.log10(5000.0), 220)
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_draws):
        k_sed = 10.0 ** rng.uniform(-3.5, -2.0)
        k_resus = 10.0 ** rng.uniform(-4.2, -3.0)
        k_bur = 10.0 ** rng.uniform(-4.2, -3.0)
        c, _ = steady_state(rt, k_sed=k_sed, k_resus=k_resus, k_bur=k_bur)
        c100, _ = steady_state(np.array([100.0]), k_sed=k_sed, k_resus=k_resus, k_bur=k_bur)
        curves.append(c / c100[0])
    qs = np.percentile(np.vstack(curves), [5, 25, 50, 75, 95], axis=0)
    out = pd.DataFrame({
        "rt_days": rt,
        "q05": qs[0],
        "q25": qs[1],
        "median": qs[2],
        "q75": qs[3],
        "q95": qs[4],
    })
    out.to_csv(output_dir / "residence_time_amplification.csv", index=False)

    flush_share, sed_share, resus_ratio = flux_budget(rt)
    pd.DataFrame({
        "rt_days": rt,
        "flush_share": flush_share,
        "net_sedimentation_share": sed_share,
        "resuspension_to_input_ratio": resus_ratio,
    }).to_csv(output_dir / "flux_partition_rt.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-box lake residence-time amplification model.")
    parser.add_argument("--n-draws", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out = run_amplification_ensemble(args.n_draws, args.seed, args.output_dir)
    for target_rt in (100.0, 446.1, 1000.0):
        idx = int(np.argmin(np.abs(out["rt_days"].to_numpy() - target_rt)))
        row = out.iloc[idx]
        print(f"RT={row['rt_days']:6.1f} d -> median={row['median']:.2f}x (P05-P95: {row['q05']:.2f}-{row['q95']:.2f}x)")


if __name__ == "__main__":
    main()
