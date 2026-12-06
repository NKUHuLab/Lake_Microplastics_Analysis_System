"""Environmental extrapolation novelty (Mahalanobis distance) and ensemble CV dispersion."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from config import MODEL_FEATURES, OUTPUT_DIR, RF_PARAMS, TARGET_VARIABLE


def compute_mahalanobis_novelty(X_train: pd.DataFrame, X_pred: pd.DataFrame, variance_threshold: float = 0.97) -> tuple[np.ndarray, float, int]:
    """Compute Mahalanobis distance in standardized PCA space retaining >=97% variance."""
    medians = X_train.median()
    scaler = StandardScaler()
    Z_train = scaler.fit_transform(X_train.fillna(medians))
    Z_pred = scaler.transform(X_pred.fillna(medians))

    pca = PCA(n_components=variance_threshold, svd_solver="full")
    T_train = pca.fit_transform(Z_train)
    T_pred = pca.transform(Z_pred)

    mean_vec = T_train.mean(axis=0)
    cov_inv = np.linalg.pinv(np.cov(T_train, rowvar=False))

    d_train = np.sqrt(np.einsum("ij,jk,ik->i", T_train - mean_vec, cov_inv, T_train - mean_vec))
    d_pred = np.sqrt(np.einsum("ij,jk,ik->i", T_pred - mean_vec, cov_inv, T_pred - mean_vec))
    threshold_99 = float(np.percentile(d_train, 99))
    return d_pred, threshold_99, int(pca.n_components_)


def compute_ensemble_cv(model: RandomForestRegressor, X_pred_filled: np.ndarray, batch_size: int = 50000) -> np.ndarray:
    """Compute relative dispersion (SD / |mean|) across individual regression trees."""
    n = X_pred_filled.shape[0]
    cv = np.empty(n, dtype=float)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X_pred_filled[start:end]
        tree_preds = np.column_stack([est.predict(xb) for est in model.estimators_])
        mu = tree_preds.mean(axis=1)
        sd = tree_preds.std(axis=1, ddof=1)
        cv[start:end] = sd / np.maximum(np.abs(mu), 1e-12)
    return cv


def compute_reliability_scores(m_dist: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine capped Mahalanobis novelty (99.9th pct) and tree CV (95th pct) into reliability classes."""
    m_cap = float(np.percentile(m_dist, 99.9))
    nov_norm = np.clip(m_dist / max(m_cap, 1e-12), 0.0, 1.0)
    cv_cap = float(np.percentile(cv, 95.0))
    cv_norm = np.clip(cv / max(cv_cap, 1e-12), 0.0, 1.0)
    reliability = 1.0 - 0.5 * (nov_norm + cv_norm)

    q25, q75 = np.percentile(reliability, [25.0, 75.0])
    rel_class = np.where(reliability >= q75, "High", np.where(reliability <= q25, "Low", "Moderate"))
    return nov_norm, reliability, rel_class


def summarize_archived_uncertainty(unc_csv: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the archived extrapolation and dispersion metrics for Extended Data Fig. 1."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(unc_csv)

    metric_rows = []
    for col, label in [
        ("mahalanobis_dist", "Mahalanobis distance (16 PCs)"),
        ("uncertainty_cv", "Tree-level CV (500 trees)"),
        ("reliability", "Combined reliability score"),
    ]:
        arr = df[col].to_numpy(dtype=float)
        qs = np.percentile(arr, [5, 25, 50, 75, 95, 99])
        metric_rows.append({
            "metric": label,
            "n_lakes": int(len(arr)),
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)),
            "min": float(arr.min()),
            "p05": float(qs[0]),
            "q25": float(qs[1]),
            "median": float(qs[2]),
            "q75": float(qs[3]),
            "p95": float(qs[4]),
            "p99": float(qs[5]),
            "max": float(arr.max()),
        })
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(output_dir / "ed1_global_metrics_summary.csv", index=False)

    cls_counts = df["reliability_class"].value_counts()
    cls_df = pd.DataFrame({
        "reliability_class": cls_counts.index,
        "n_lakes": cls_counts.values.astype(int),
        "share_pct": 100.0 * cls_counts.values / len(df),
    })
    cls_df.to_csv(output_dir / "ed1_reliability_classes.csv", index=False)
    return metrics_df, cls_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute or summarize per-lake environmental novelty and ensemble dispersion.")
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--predict-csv", type=Path, default=None)
    parser.add_argument("--summarize-archived", type=Path, default=None, help="Archived per_lake_novelty_uncertainty.csv.gz.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "uncertainty")
    args = parser.parse_args()

    if args.summarize_archived is not None:
        metrics_df, cls_df = summarize_archived_uncertainty(args.summarize_archived, args.output_dir)
        print(metrics_df.to_string(index=False))
        print("\n" + cls_df.to_string(index=False))
        return

    if args.train_csv is None or args.predict_csv is None:
        parser.error("Provide --train-csv and --predict-csv, or use --summarize-archived.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(args.train_csv).dropna(subset=[TARGET_VARIABLE])
    pred_df = pd.read_csv(args.predict_csv)

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET_VARIABLE].astype(float)
    X_pred = pred_df[MODEL_FEATURES]

    medians = X_train.median()
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_train.fillna(medians), y_train)

    m_dist, p99_thr, n_pcs = compute_mahalanobis_novelty(X_train, X_pred)
    cv = compute_ensemble_cv(model, X_pred.fillna(medians).to_numpy())
    nov_norm, reliability, rel_class = compute_reliability_scores(m_dist, cv)

    out = pd.DataFrame({
        "lon": pred_df["lon"],
        "lat": pred_df["lat"],
        "mahalanobis_dist": m_dist,
        "novelty_norm": nov_norm,
        "uncertainty_cv": cv,
        "reliability": reliability,
        "reliability_class": rel_class,
    })
    out.to_csv(args.output_dir / "per_lake_novelty_uncertainty.csv.gz", index=False, compression="gzip")
    print(f"PCs retained: {n_pcs}, 99th-pct training Mahalanobis threshold: {p99_thr:.2f}")
    print(f"Within environmental domain: {(m_dist <= p99_thr).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
