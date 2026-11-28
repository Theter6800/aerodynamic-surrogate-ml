"""Airfoil geometry parameterization: physical descriptors, CST fitting, and train-only PCA.

Provides smooth Kulfan Class-Shape Transformation (CST) fitting & reconstruction,
aerodynamic geometric descriptors, and train-split-only PCA mode extraction.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _bernstein_matrix(x: np.ndarray, order: int) -> np.ndarray:
    """Evaluate Bernstein polynomial basis matrix B[i, k] = C(order, k) * x^k * (1-x)^(order-k)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    n = order
    cols = []
    for k in range(n + 1):
        coeff = float(math.comb(n, k))
        cols.append(coeff * (x**k) * ((1.0 - x) ** (n - k)))
    return np.column_stack(cols)


def cst_basis_matrix(
    x: np.ndarray,
    order: int = 7,
    n1: float = 0.5,
    n2: float = 1.0,
) -> np.ndarray:
    """Compute Kulfan class-weighted Bernstein basis matrix C(x) * B(x)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    class_fn = (x**n1) * ((1.0 - x) ** n2)
    bern = _bernstein_matrix(x, order=order)
    return class_fn[:, None] * bern


def fit_cst_surface(
    x: np.ndarray,
    y: np.ndarray,
    order: int = 7,
    reg_lambda: float = 1e-10,
) -> Tuple[np.ndarray, float]:
    """Fit CST weights and trailing-edge ordinate to one airfoil surface (upper or lower)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    y_te = float(y[-1])
    y_shape = y - x * y_te

    basis = cst_basis_matrix(x, order=order)
    # Solve (B^T B + lambda I) w = B^T y_shape for numerical stability at endpoints
    n_weights = order + 1
    gram = basis.T @ basis + reg_lambda * np.eye(n_weights)
    rhs = basis.T @ y_shape
    weights = np.linalg.solve(gram, rhs)
    return weights, y_te


def reconstruct_cst_surface(
    x: np.ndarray,
    weights: np.ndarray,
    y_te: float,
) -> np.ndarray:
    """Reconstruct surface y-coordinates from CST Bernstein weights and TE ordinate."""
    order = len(weights) - 1
    basis = cst_basis_matrix(x, order=order)
    return basis @ np.asarray(weights, dtype=np.float64) + np.asarray(x, dtype=np.float64) * float(y_te)


def fit_cst_airfoil(
    xss: np.ndarray,
    yss: np.ndarray,
    xps: np.ndarray,
    yps: np.ndarray,
    order: int = 7,
) -> Dict[str, Any]:
    """Fit upper and lower CST parameters and compute reconstruction RMSE."""
    w_up, y_te_up = fit_cst_surface(xss, yss, order=order)
    w_lo, y_te_lo = fit_cst_surface(xps, yps, order=order)

    yss_hat = reconstruct_cst_surface(xss, w_up, y_te_up)
    yps_hat = reconstruct_cst_surface(xps, w_lo, y_te_lo)

    err_all = np.concatenate([yss - yss_hat, yps - yps_hat])
    rmse = float(np.sqrt(np.mean(err_all**2)))
    max_abs_err = float(np.max(np.abs(err_all)))

    return {
        "w_upper": w_up,
        "w_lower": w_lo,
        "y_te_upper": y_te_up,
        "y_te_lower": y_te_lo,
        "te_gap": y_te_up - y_te_lo,
        "reconstruction_rmse": rmse,
        "reconstruction_max_abs_err": max_abs_err,
    }


def compute_geometric_descriptors(
    xss: np.ndarray,
    yss: np.ndarray,
    xps: np.ndarray,
    yps: np.ndarray,
) -> Dict[str, float]:
    """Compute interpretable aerodynamic shape descriptors for one airfoil."""
    xss = np.asarray(xss, dtype=np.float64)
    yss = np.asarray(yss, dtype=np.float64)
    xps = np.asarray(xps, dtype=np.float64)
    yps = np.asarray(yps, dtype=np.float64)

    x_grid = np.linspace(0.0, 1.0, 201)
    y_up = np.interp(x_grid, xss, yss)
    y_lo = np.interp(x_grid, xps, yps)

    thickness = y_up - y_lo
    camber = 0.5 * (y_up + y_lo)

    idx_t = int(np.argmax(thickness))
    idx_c = int(np.argmax(np.abs(camber)))

    # Leading-edge radius estimate from parabolic thickness relation t(x) ~ 2*sqrt(2*R_LE*x) near x in [0.005, 0.04]
    le_mask = (x_grid >= 0.005) & (x_grid <= 0.04)
    t_le = np.maximum(thickness[le_mask], 0.0)
    x_le = x_grid[le_mask]
    r_le_est = float(np.median((t_le**2) / (8.0 * x_le)))

    # Trailing-edge wedge angle from last 10% chord slopes
    te_mask = x_grid >= 0.90
    slope_up = np.polyfit(x_grid[te_mask], y_up[te_mask], 1)[0]
    slope_lo = np.polyfit(x_grid[te_mask], y_lo[te_mask], 1)[0]
    te_wedge_deg = float(np.degrees(np.arctan(slope_lo) - np.arctan(slope_up)))

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    area_c2 = float(trapz_fn(thickness, x_grid))

    return {
        "max_thickness_c": float(thickness[idx_t]),
        "x_max_thickness_c": float(x_grid[idx_t]),
        "max_camber_c": float(camber[idx_c]),
        "x_max_camber_c": float(x_grid[idx_c]),
        "thickness_at_25c": float(np.interp(0.25, x_grid, thickness)),
        "thickness_at_50c": float(np.interp(0.50, x_grid, thickness)),
        "thickness_at_75c": float(np.interp(0.75, x_grid, thickness)),
        "camber_at_25c": float(np.interp(0.25, x_grid, camber)),
        "camber_at_50c": float(np.interp(0.50, x_grid, camber)),
        "camber_at_75c": float(np.interp(0.75, x_grid, camber)),
        "le_radius_est": r_le_est,
        "te_gap": float(y_up[-1] - y_lo[-1]),
        "te_wedge_angle_deg": te_wedge_deg,
        "area_c2": area_c2,
    }


def build_airfoil_feature_tables(
    geom_npz_path: str,
    splits_csv_path: str,
    cst_order: int = 7,
    pca_n_components: int = 16,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute per-airfoil descriptors, CST weights, and train-only PCA modes."""
    import pandas as pd

    npz = np.load(geom_npz_path, allow_pickle=True)
    splits_df = pd.read_csv(splits_csv_path)

    stem_to_idx = {str(s): i for i, s in enumerate(npz["file_stems"])}
    xss_all = npz["xss"]
    yss_all = npz["yss"]
    xps_all = npz["xps"]
    yps_all = npz["yps"]

    desc_rows = []
    cst_rows = []
    raw_vecs = []
    cst_rmses = []

    for row in splits_df.itertuples(index=False):
        idx = stem_to_idx[str(row.file_stem)]
        xss, yss, xps, yps = xss_all[idx], yss_all[idx], xps_all[idx], yps_all[idx]

        desc = compute_geometric_descriptors(xss, yss, xps, yps)
        desc["file_stem"] = row.file_stem
        desc_rows.append(desc)

        cst = fit_cst_airfoil(xss, yss, xps, yps, order=cst_order)
        cst_dict: Dict[str, float | str] = {"file_stem": row.file_stem}
        for k, val in enumerate(cst["w_upper"]):
            cst_dict[f"cst_u_{k}"] = float(val)
        for k, val in enumerate(cst["w_lower"]):
            cst_dict[f"cst_l_{k}"] = float(val)
        cst_dict["cst_y_te_upper"] = float(cst["y_te_upper"])
        cst_dict["cst_y_te_lower"] = float(cst["y_te_lower"])
        cst_dict["cst_recon_rmse"] = float(cst["reconstruction_rmse"])
        cst_rows.append(cst_dict)
        cst_rmses.append(cst["reconstruction_rmse"])

        raw_vecs.append(np.concatenate([yss, yps]))

    desc_df = pd.DataFrame(desc_rows)
    cst_df = pd.DataFrame(cst_rows)
    vec_mat = np.vstack(raw_vecs)

    # Fit PCA strictly on training airfoils only!
    train_mask = (splits_df["split"] == "train").to_numpy()
    pca_scaler = StandardScaler()
    vec_train_scaled = pca_scaler.fit_transform(vec_mat[train_mask])
    pca = PCA(n_components=pca_n_components, random_state=seed)
    pca.fit(vec_train_scaled)

    pca_scores = pca.transform(pca_scaler.transform(vec_mat))
    pca_cols = [f"pca_{k}" for k in range(pca_n_components)]
    pca_df = pd.DataFrame(pca_scores, columns=pca_cols)
    pca_df.insert(0, "file_stem", splits_df["file_stem"].values)

    return {
        "descriptors": desc_df,
        "cst": cst_df,
        "pca": pca_df,
        "pca_scaler": pca_scaler,
        "pca_model": pca,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cst_rmse_summary": {
            "mean": float(np.mean(cst_rmses)),
            "median": float(np.median(cst_rmses)),
            "p95": float(np.quantile(cst_rmses, 0.95)),
            "max": float(np.max(cst_rmses)),
        },
    }
