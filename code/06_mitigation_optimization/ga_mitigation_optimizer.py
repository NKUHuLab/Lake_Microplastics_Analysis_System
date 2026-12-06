"""Per-lake constrained genetic-algorithm mitigation optimizer (geatpy)."""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_global_modeling"))
from config import MODEL_FEATURES

DIMENSION = len(MODEL_FEATURES)
FIXED_FEATURES = {
    "Lake_area",
    "Shore_dev",
    "Vol_total",
    "Res_time",
    "Total_POP_SERVED",
    "Average_DF",
    "prec",
    "emis_tyre_TSP_HEG",
    "emis_brake_TSP_HEG",
    "PM2_5",
    "PM10",
    "Total_Plast",
}
FIXED_INDICES = [MODEL_FEATURES.index(f) for f in MODEL_FEATURES if f in FIXED_FEATURES]

WWTP_PRI_IDX = MODEL_FEATURES.index("Primary_Waste_Discharge")
WWTP_SEC_IDX = MODEL_FEATURES.index("Secondary_Waste_Discharge")
WWTP_ADV_IDX = MODEL_FEATURES.index("Advanced_Waste_Discharge")
ROAD_PAVED_IDX = MODEL_FEATURES.index("RSE_paved")
ROAD_GRAVEL_IDX = MODEL_FEATURES.index("RSE_gravel")
ROAD_OTHER_IDX = MODEL_FEATURES.index("RSE_other")
MISMANAGED_PLASTIC_IDX = MODEL_FEATURES.index("Mismanaged")
FISHERY_IDX = MODEL_FEATURES.index("fish_gdp_sqkm")
CULTIVATED_LAND_IDX = MODEL_FEATURES.index("Cultivated_land")
ARTIFICIAL_SURFACE_IDX = MODEL_FEATURES.index("Artificial_surface")

REQUIRED_CONSTRAINT_COLS = [
    "Constraint_LU_Cultivated_Land_Lower",
    "Constraint_LU_Cultivated_Land_Upper",
    "Constraint_LU_Artificialsurface_Lower",
    "Constraint_LU_Artificialsurface_Upper",
    "Constraint_WW_Advanced_Upper",
    "Constraint_WW_Sec_Plus_Adv_Upper",
    "Constraint_WW_Primary_Lower",
    "Constraint_RSE_Paved_Upper",
    "Constraint_RSE_Gravel_Plus_Paved_Upper",
    "Constraint_RSE_Other_Lower",
    "Constraint_Mismanaged_Lower",
    "Constraint_Fishery_GDP_Lower",
    "Constraint_Fishery_GDP_Upper",
]


def _is_missing(*vals: float) -> bool:
    return any(pd.isna(v) or not np.isfinite(v) for v in vals)


def build_bounds(row: pd.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """Construct feasibility lower and upper bound vectors for one lake row."""
    base_vals = [float(row[f]) for f in MODEL_FEATURES]
    if _is_missing(*base_vals):
        return None

    lb = np.zeros(DIMENSION, dtype=float)
    ub = np.zeros(DIMENSION, dtype=float)
    for j in FIXED_INDICES:
        lb[j] = ub[j] = base_vals[j]

    # Wastewater discharge volumes (primary, secondary, advanced)
    ww_pri = base_vals[WWTP_PRI_IDX]
    ww_sec = base_vals[WWTP_SEC_IDX]
    ww_adv = base_vals[WWTP_ADV_IDX]
    ww_sum = ww_pri + ww_sec + ww_adv
    pri_min = row["Constraint_WW_Primary_Lower"]
    adv_max = row["Constraint_WW_Advanced_Upper"]

    if _is_missing(ww_pri, ww_sec, ww_adv, pri_min):
        lb[WWTP_PRI_IDX] = ub[WWTP_PRI_IDX] = ww_pri
    else:
        lb[WWTP_PRI_IDX] = max(0.0, float(pri_min))
        ub[WWTP_PRI_IDX] = ww_sum

    lb[WWTP_SEC_IDX] = max(0.0, ww_sec)
    ub[WWTP_SEC_IDX] = ww_sum

    if _is_missing(ww_adv, adv_max):
        lb[WWTP_ADV_IDX] = ub[WWTP_ADV_IDX] = ww_adv
    else:
        lb[WWTP_ADV_IDX] = max(0.0, ww_adv)
        ub[WWTP_ADV_IDX] = float(adv_max)

    # Road surface indices (paved, gravel, other)
    rd_paved = base_vals[ROAD_PAVED_IDX]
    rd_gravel = base_vals[ROAD_GRAVEL_IDX]
    rd_other = base_vals[ROAD_OTHER_IDX]
    rse_sum = rd_paved + rd_gravel + rd_other
    paved_max = row["Constraint_RSE_Paved_Upper"]
    other_min = row["Constraint_RSE_Other_Lower"]

    if _is_missing(rd_paved, paved_max):
        lb[ROAD_PAVED_IDX] = ub[ROAD_PAVED_IDX] = rd_paved
    else:
        lb[ROAD_PAVED_IDX] = max(0.0, rd_paved)
        ub[ROAD_PAVED_IDX] = float(paved_max)

    lb[ROAD_GRAVEL_IDX] = max(0.0, rd_gravel)
    ub[ROAD_GRAVEL_IDX] = rse_sum

    if _is_missing(rd_paved, rd_gravel, rd_other, other_min):
        lb[ROAD_OTHER_IDX] = ub[ROAD_OTHER_IDX] = rd_other
    else:
        lb[ROAD_OTHER_IDX] = max(0.0, float(other_min))
        ub[ROAD_OTHER_IDX] = rse_sum

    # Mismanaged plastic waste
    mpw = base_vals[MISMANAGED_PLASTIC_IDX]
    mpw_min = row["Constraint_Mismanaged_Lower"]
    if _is_missing(mpw, mpw_min) or mpw == 0.0:
        lb[MISMANAGED_PLASTIC_IDX] = ub[MISMANAGED_PLASTIC_IDX] = mpw
    else:
        lb[MISMANAGED_PLASTIC_IDX] = max(0.0, float(mpw_min))
        ub[MISMANAGED_PLASTIC_IDX] = mpw

    # Fishery intensity (ratio bounds relative to baseline)
    fish = base_vals[FISHERY_IDX]
    fish_lo = row["Constraint_Fishery_GDP_Lower"]
    fish_hi = row["Constraint_Fishery_GDP_Upper"]
    if _is_missing(fish, fish_lo, fish_hi):
        lb[FISHERY_IDX] = ub[FISHERY_IDX] = fish
    else:
        lb[FISHERY_IDX] = max(0.0, fish * float(fish_lo))
        ub[FISHERY_IDX] = fish * float(fish_hi)

    # Cultivated land and artificial surface
    cult = base_vals[CULTIVATED_LAND_IDX]
    cult_lo = row["Constraint_LU_Cultivated_Land_Lower"]
    cult_hi = row["Constraint_LU_Cultivated_Land_Upper"]
    if _is_missing(cult, cult_lo, cult_hi):
        lb[CULTIVATED_LAND_IDX] = ub[CULTIVATED_LAND_IDX] = cult
    else:
        lb[CULTIVATED_LAND_IDX] = max(0.0, float(cult_lo))
        ub[CULTIVATED_LAND_IDX] = float(cult_hi)

    art = base_vals[ARTIFICIAL_SURFACE_IDX]
    art_lo = row["Constraint_LU_Artificialsurface_Lower"]
    art_hi = row["Constraint_LU_Artificialsurface_Upper"]
    if _is_missing(art, art_lo, art_hi):
        lb[ARTIFICIAL_SURFACE_IDX] = ub[ARTIFICIAL_SURFACE_IDX] = art
    else:
        lb[ARTIFICIAL_SURFACE_IDX] = max(0.0, float(art_lo))
        ub[ARTIFICIAL_SURFACE_IDX] = float(art_hi)

    lb = np.minimum(lb, ub)
    if np.any(~np.isfinite(lb)) or np.any(~np.isfinite(ub)):
        return None
    return lb, ub


def run_optimization(model_path: Path, constraints_csv: Path, output_dir: Path, start_row: int, end_row: int | None) -> None:
    """Solve single-objective constrained mitigation optimization across lake rows.

    Post-processing clips optimized concentrations at the baseline prediction
    (`optimal_ln_mp <= baseline_ln_mp`) so stochastic solver draws never report
    an increase above baseline status.
    """
    import geatpy as ea
    import joblib

    class LakeMitigationProblem(ea.Problem):
        def __init__(self, lb, ub, row, predictor):
            super().__init__("LakeMitigation", 1, [1], DIMENSION, [0] * DIMENSION, lb, ub)
            self.ww_init = float(row["Primary_Waste_Discharge"] + row["Secondary_Waste_Discharge"] + row["Advanced_Waste_Discharge"])
            self.rse_init = float(row["RSE_paved"] + row["RSE_gravel"] + row["RSE_other"])
            ww_cap = row["Constraint_WW_Sec_Plus_Adv_Upper"]
            rse_cap = row["Constraint_RSE_Gravel_Plus_Paved_Upper"]
            self.ww_cap = self.ww_init if _is_missing(ww_cap) else float(ww_cap)
            self.rse_cap = self.rse_init if _is_missing(rse_cap) else float(rse_cap)
            self.predictor = predictor

        def aimFunc(self, pop):
            v = np.nan_to_num(pop.Phen, nan=0.0)
            pop.ObjV = self.predictor.predict(v).reshape(-1, 1)
            eps = 1e-6
            cv1 = np.abs((v[:, WWTP_PRI_IDX] + v[:, WWTP_SEC_IDX] + v[:, WWTP_ADV_IDX]) - self.ww_init) - eps
            cv2 = np.abs((v[:, ROAD_PAVED_IDX] + v[:, ROAD_GRAVEL_IDX] + v[:, ROAD_OTHER_IDX]) - self.rse_init) - eps
            cv3 = (v[:, WWTP_SEC_IDX] + v[:, WWTP_ADV_IDX]) - self.ww_cap
            cv4 = (v[:, ROAD_PAVED_IDX] + v[:, ROAD_GRAVEL_IDX]) - self.rse_cap
            pop.CV = np.column_stack([cv1, cv2, cv3, cv4])

    output_dir.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_path)
    df = pd.read_csv(constraints_csv)
    missing_cols = [c for c in MODEL_FEATURES + REQUIRED_CONSTRAINT_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in constraints CSV: {missing_cols}")

    stop_row = len(df) if end_row is None else min(end_row, len(df))
    opt_y, opt_x = [], []
    for i in range(start_row, stop_row):
        row = df.iloc[i]
        bounds = build_bounds(row)
        if bounds is None:
            opt_y.append(np.nan)
            opt_x.append([np.nan] * DIMENSION)
            continue
        lb, ub = bounds
        base_x = np.array([float(row[f]) for f in MODEL_FEATURES], dtype=float)
        base_y = float(model.predict(base_x.reshape(1, -1))[0])

        problem = LakeMitigationProblem(lb, ub, row, model)
        algo = ea.soea_EGA_templet(problem, ea.Population(Encoding="RI", NIND=50), MAXGEN=100, logTras=0)
        res = ea.optimize(algo, seed=1, verbose=False, drawing=0, outputMsg=False)
        if res["success"]:
            cand_y = float(res["optPop"].ObjV[0, 0])
            if cand_y <= base_y:
                opt_y.append(cand_y)
                opt_x.append(res["optPop"].Phen[0, :].tolist())
            else:
                opt_y.append(base_y)
                opt_x.append(base_x.tolist())
        else:
            opt_y.append(base_y)
            opt_x.append(base_x.tolist())

    suffix = f"_{start_row}_to_{stop_row - 1}"
    pd.DataFrame({"optimal_ln_mp": opt_y}).to_csv(output_dir / f"optimal_y{suffix}.csv", index=False)
    pd.DataFrame(opt_x, columns=MODEL_FEATURES).to_csv(output_dir / f"optimal_x{suffix}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-lake genetic algorithm mitigation optimization.")
    parser.add_argument("--model-pkl", type=Path, required=True)
    parser.add_argument("--constraints-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/optimization"))
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--end-row", type=int, default=None)
    args = parser.parse_args()
    run_optimization(args.model_pkl, args.constraints_csv, args.output_dir, args.start_row, args.end_row)


if __name__ == "__main__":
    main()
