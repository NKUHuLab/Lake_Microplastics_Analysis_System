"""Full-sample categorical-interaction HC3 GLM (Fig. 2a) and tertile-stratified GAM (Fig. 2b)."""

import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "hydrology"

PREDICTORS = [
    "Primary_Waste_Discharge",
    "Secondary_Waste_Discharge",
    "Advanced_Waste_Discharge",
    "RSE_paved",
    "RSE_gravel",
    "RSE_other",
    "Mismanaged",
    "fish_gdp_sqkm",
    "Cultivated_land",
    "Artificial_surface",
]
MODERATORS = ["Res_time", "Shore_dev"]
LOG_TRANSFORM = {"Mismanaged", "fish_gdp_sqkm", "Res_time", "Lake_area", "Vol_total"}
GROUPS = ["Low", "Medium", "High"]


def make_tertiles(series: pd.Series) -> pd.Series:
    """Assign tertiles by rank, breaking ties by input row order."""
    return pd.qcut(series.rank(method="first"), q=3, labels=GROUPS).astype(str)


def transform_standardize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Apply log1p to skewed predictors and z-standardize using population SD (ddof=0)."""
    out = pd.DataFrame(index=df.index)
    for col in cols:
        x = pd.to_numeric(df[col], errors="coerce").astype(float)
        if col in LOG_TRANSFORM:
            x = np.log1p(x.clip(lower=0.0))
        sd = float(x.std(ddof=0))
        sd = sd if np.isfinite(sd) and sd > 0 else 1.0
        out[col] = (x - float(x.mean())) / sd
    return out


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit Gaussian GLM via OLS and compute HC3 heteroskedasticity-consistent covariance."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    hat_diag = np.sum((X @ xtx_inv) * X, axis=1)
    adj = resid / np.maximum(1.0 - hat_diag, 1e-8)
    meat = X.T @ ((adj[:, None] ** 2) * X)
    cov = xtx_inv @ meat @ xtx_inv
    return beta, cov


def fit_full_interaction_glm(df: pd.DataFrame, moderator: str, target: str = "ln") -> pd.DataFrame:
    """Fit ln(MP) ~ all 10 predictors + moderator_group + feature:moderator_group with HC3 SEs."""
    needed = [target, moderator] + PREDICTORS
    sub = df[needed].apply(pd.to_numeric, errors="coerce").dropna().copy()
    Xz = transform_standardize(sub, PREDICTORS)
    y = sub[target].to_numpy(dtype=float)
    mod_grp = make_tertiles(sub[moderator])
    is_med = (mod_grp == "Medium").to_numpy(dtype=float)
    is_high = (mod_grp == "High").to_numpy(dtype=float)

    rows = []
    for focal in PREDICTORS:
        f_idx = PREDICTORS.index(focal)
        xf = Xz[focal].to_numpy(dtype=float)
        X_mat = np.column_stack([
            np.ones(len(sub)),
            Xz[PREDICTORS].to_numpy(dtype=float),
            is_med,
            is_high,
            xf * is_med,
            xf * is_high,
        ])
        beta, cov = ols_hc3(X_mat, y)
        p_dim = X_mat.shape[1]
        contrasts = {
            "Low": np.zeros(p_dim),
            "Medium": np.zeros(p_dim),
            "High": np.zeros(p_dim),
        }
        contrasts["Low"][1 + f_idx] = 1.0
        contrasts["Medium"][1 + f_idx] = 1.0
        contrasts["Medium"][p_dim - 2] = 1.0
        contrasts["High"][1 + f_idx] = 1.0
        contrasts["High"][p_dim - 1] = 1.0

        for grp in GROUPS:
            c = contrasts[grp]
            est = float(c @ beta)
            var = float(c @ cov @ c)
            se = math.sqrt(max(var, 0.0))
            z = est / se if se > 0 else np.nan
            p_val = float(math.erfc(abs(z) / math.sqrt(2.0))) if np.isfinite(z) else np.nan
            n_grp = int((mod_grp == grp).sum())
            n_nz = int(((sub[focal] > 0) & (mod_grp == grp)).sum())
            rows.append({
                "moderator": moderator,
                "group": grp,
                "predictor": focal,
                "n_group": n_grp,
                "n_nonzero": n_nz,
                "beta": est,
                "se_hc3": se,
                "ci_low": est - 1.96 * se,
                "ci_high": est + 1.96 * se,
                "p_value": p_val,
            })
    return pd.DataFrame(rows)


def fit_gam_curve(x: np.ndarray, y: np.ndarray, n_splines: int = 6, grid_size: int = 160) -> pd.DataFrame:
    """Fit a Gaussian GAM smooth over a uniform predictor grid using fixed spline count."""
    from pygam import LinearGAM, s

    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    splines = max(5, min(n_splines, np.unique(xv).size - 1))
    gam = LinearGAM(s(0, n_splines=splines)).fit(xv.reshape(-1, 1), yv)
    grid = np.linspace(xv.min(), xv.max(), grid_size)
    pred = gam.predict(grid.reshape(-1, 1))
    ci = gam.confidence_intervals(grid.reshape(-1, 1), width=0.95)
    return pd.DataFrame({
        "Grid_Index": np.arange(1, grid_size + 1, dtype=int),
        "Predictor_x": grid,
        "GAM_Fitted_ln_MP": pred,
        "CI_Lower_95": ci[:, 0],
        "CI_Upper_95": ci[:, 1],
    })


def run_fig2b_gam_from_source_data(source_data_fig2: Path, output_dir: Path) -> pd.DataFrame:
    """Fit the 18 GAM curves in Fig. 2b from the Source Data observations."""
    df = pd.read_excel(source_data_fig2, sheet_name="Fig2B_GAM_Scatter_773")
    moderators = [
        ("Res_time", "Res_time_tertile"),
        ("Shore_dev", "Shore_dev_tertile"),
    ]
    predictors = ["Wastewater_PC1", "Cultivated_land_pct", "ln1p_Fishery_GDP_density"]
    curves = []
    for mod_name, mod_col in moderators:
        for pred_col in predictors:
            if pred_col not in df.columns or mod_col not in df.columns:
                continue
            for grp in GROUPS:
                sub = df[df[mod_col].astype(str) == grp]
                if len(sub) < 12:
                    continue
                c = fit_gam_curve(
                    sub[pred_col].to_numpy(dtype=float),
                    sub["ln_MP_abundance"].to_numpy(dtype=float),
                    n_splines=6,
                    grid_size=160,
                )
                c.insert(0, "N_group", int(len(sub)))
                c.insert(0, "Tertile_Group", grp)
                c.insert(0, "Predictor", pred_col)
                c.insert(0, "Moderator", mod_name)
                curves.append(c)
    out = pd.concat(curves, ignore_index=True)
    out.to_csv(output_dir / "fig2b_gam_curves.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HC3 categorical-interaction GLM (Fig. 2a) or tertile GAM (Fig. 2b).")
    parser.add_argument("--input-csv", type=Path, default=None, help="CSV with ln, Res_time, Shore_dev, and 10 focal predictors.")
    parser.add_argument("--source-data-fig2", type=Path, default=None, help="Source_Data_Fig2.xlsx to fit Fig. 2b GAM curves.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.input_csv is None and args.source_data_fig2 is None:
        parser.error("Provide --input-csv for the Fig. 2a GLM or --source-data-fig2 for the Fig. 2b GAM.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
        tables = [fit_full_interaction_glm(df, mod) for mod in MODERATORS if mod in df.columns]
        out_df = pd.concat(tables, ignore_index=True)
        out_df.to_csv(args.output_dir / "hydrology_glm_moderation.csv", index=False)
        print(f"Saved {len(out_df)} HC3 interaction estimates to {args.output_dir / 'hydrology_glm_moderation.csv'}")

    if args.source_data_fig2 is not None:
        gam_df = run_fig2b_gam_from_source_data(args.source_data_fig2, args.output_dir)
        print(f"Saved {len(gam_df)} GAM curve points to {args.output_dir / 'fig2b_gam_curves.csv'}")


if __name__ == "__main__":
    main()
