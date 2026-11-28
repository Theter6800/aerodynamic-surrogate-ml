"""Reusable aerodynamic surrogate inference engine for Phase 4 & deployment.

Loads the locked Phase 3 ResNetMLP_Hybrid_Huber model and train-fitted
preprocessors (PCA, X scaler, Y scaler) to predict Cl, Cd, Cm, and L/D
from:
1. Held-out / dataset airfoils (by file_stem)
2. Parametric NACA 4-digit airfoils
3. User-supplied Selig or Lednicer .dat/.txt airfoil coordinates
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import PchipInterpolator

from src.features.build_features import DESCRIPTOR_COLS, FLOW_COLS, get_project_root
from src.geometry.parameterize import compute_geometric_descriptors, fit_cst_airfoil
from src.geometry.validate import validate_single_airfoil_geometry
from src.models.neural_surrogate import ResNetMLP
from src.models.train_nn import scaled_to_physical_targets


@dataclass
class AirfoilGeometry:
    """Standardized 100-point suction/pressure surface representation."""

    name: str
    xss: np.ndarray
    yss: np.ndarray
    xps: np.ndarray
    yps: np.ndarray


def generate_naca4_airfoil(code: str = "2412", n_points: int = 100) -> AirfoilGeometry:
    """Generate a standard NACA 4-digit airfoil with cosine-clustered x stations."""
    cleaned = code.strip()
    if len(cleaned) != 4 or not cleaned.isdigit():
        raise ValueError(f"Expected 4-digit NACA code (e.g. '2412'), got '{code}'")

    m = int(cleaned[0]) / 100.0
    p = int(cleaned[1]) / 10.0
    t = int(cleaned[2:]) / 100.0
    if not (0.01 <= t <= 0.40):
        raise ValueError(f"NACA thickness ratio out of valid range [0.01, 0.40]: {t}")

    # Linear x in [0, 1] matching NASA dataset grid
    x = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )

    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(
            x < p,
            (m / (p**2)) * (2.0 * p * x - x**2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc_dx = np.where(
            x < p,
            (2.0 * m / (p**2)) * (p - x),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - x),
        )

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Re-interpolate onto uniform x in [0, 1] via PCHIP so xss == xps == x
    xu[0], xl[0], xu[-1], xl[-1] = 0.0, 0.0, 1.0, 1.0
    yss = PchipInterpolator(xu, yu)(x)
    yps = PchipInterpolator(xl, yl)(x)

    return AirfoilGeometry(
        name=f"NACA {cleaned}",
        xss=x,
        yss=yss,
        xps=x,
        yps=yps,
    )


def parse_airfoil_dat_text(raw_text: str, name: str = "Custom Airfoil", n_points: int = 100) -> AirfoilGeometry:
    """Parse Selig (TE->LE->TE) or Lednicer (two blocks LE->TE) airfoil coordinates."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 10:
        raise ValueError("Airfoil file must contain at least 10 coordinate rows.")

    parsed_blocks: List[List[Tuple[float, float]]] = [[]]
    header_name = name

    for idx, ln in enumerate(lines):
        parts = ln.replace(",", " ").split()
        if len(parts) == 2:
            try:
                xv, yv = float(parts[0]), float(parts[1])
                # Skip Lednicer point-count header line if integers > 1 at top
                if idx <= 2 and xv > 5.0 and yv > 5.0 and float(int(xv)) == xv and float(int(yv)) == yv:
                    if parsed_blocks[-1]:
                        parsed_blocks.append([])
                    continue
                if not (np.isfinite(xv) and np.isfinite(yv)):
                    raise ValueError("Non-finite coordinate encountered.")
                parsed_blocks[-1].append((xv, yv))
                continue
            except ValueError:
                pass
        if idx == 0:
            header_name = ln[:60]
        elif parsed_blocks[-1]:
            parsed_blocks.append([])

    blocks = [np.array(b, dtype=np.float64) for b in parsed_blocks if len(b) >= 4]
    if not blocks:
        raise ValueError("Could not parse valid (x, y) coordinate pairs from input.")

    if len(blocks) >= 2:
        # Lednicer format: upper block LE->TE, lower block LE->TE
        up_raw, lo_raw = blocks[0], blocks[1]
        if np.mean(lo_raw[:, 1]) > np.mean(up_raw[:, 1]):
            up_raw, lo_raw = lo_raw, up_raw
    else:
        # Selig format: TE -> LE -> TE
        pts = blocks[0]
        le_idx = int(np.argmin(pts[:, 0]))
        if le_idx < 2 or le_idx > len(pts) - 3:
            raise ValueError("Could not locate leading edge cleanly in Selig coordinate block.")
        first_half = pts[: le_idx + 1][::-1]
        second_half = pts[le_idx:]
        if np.mean(first_half[:, 1]) >= np.mean(second_half[:, 1]):
            up_raw, lo_raw = first_half, second_half
        else:
            up_raw, lo_raw = second_half, first_half

    # Normalize chord to [0, 1] using global min/max x
    x_min = float(min(up_raw[:, 0].min(), lo_raw[:, 0].min()))
    x_max = float(max(up_raw[:, 0].max(), lo_raw[:, 0].max()))
    chord = x_max - x_min
    if chord <= 1e-6:
        raise ValueError("Degenerate airfoil chord length <= 0.")

    up_x = (up_raw[:, 0] - x_min) / chord
    up_y = up_raw[:, 1] / chord
    lo_x = (lo_raw[:, 0] - x_min) / chord
    lo_y = lo_raw[:, 1] / chord

    # Enforce strictly increasing x for PCHIP interpolation
    def _dedup_sort(xa: np.ndarray, ya: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        order = np.argsort(xa, kind="mergesort")
        xa, ya = xa[order], ya[order]
        keep = np.concatenate([[True], np.diff(xa) > 1e-9])
        return xa[keep], ya[keep]

    up_x, up_y = _dedup_sort(up_x, up_y)
    lo_x, lo_y = _dedup_sort(lo_x, lo_y)
    if len(up_x) < 4 or len(lo_x) < 4:
        raise ValueError("Insufficient distinct chordwise points on upper or lower surface.")

    x_grid = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    yss = PchipInterpolator(up_x, up_y, extrapolate=True)(x_grid)
    yps = PchipInterpolator(lo_x, lo_y, extrapolate=True)(x_grid)

    diag = validate_single_airfoil_geometry(header_name, x_grid, yss, x_grid, yps)
    if diag["is_malformed"]:
        raise ValueError(
            f"Uploaded geometry failed validation (surface crossing or invalid thickness: "
            f"min_interior_t={diag['min_interior_thickness']:.4f})."
        )

    return AirfoilGeometry(name=header_name, xss=x_grid, yss=yss, xps=x_grid, yps=yps)


class AirfoilSurrogatePredictor:
    """End-to-end predictor wrapping locked ResNetMLP_Hybrid_Huber and train-fitted transforms."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = root if root is not None else get_project_root()
        models_dir = self.root / "models"
        processed_dir = self.root / "data" / "processed"

        self.geom_transformers = joblib.load(models_dir / "phase2_geometry_transformers.joblib")
        self.bundle = joblib.load(models_dir / "phase3_surrogate_bundle.joblib")
        ckpt = torch.load(models_dir / "phase3_resnet_mlp.pt", map_location="cpu", weights_only=False)

        self.cst_order = int(self.geom_transformers["cst_order"])
        self.pca_scaler = self.geom_transformers["pca_scaler"]
        self.pca_model = self.geom_transformers["pca_model"]

        self.x_scaler = self.bundle["x_scaler_hyb"]
        self.y_scaler = self.bundle["y_scaler"]
        self.feature_cols: List[str] = list(ckpt["feature_cols"])

        self.device = torch.device("cpu")
        self.model = ResNetMLP(
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            num_blocks=ckpt["num_blocks"],
            dropout=ckpt["dropout"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # Optional lazy handles to processed catalog for dataset airfoil lookup
        self._processed_dir = processed_dir

    def featurize_geometry(self, geom: AirfoilGeometry) -> Dict[str, Any]:
        """Compute CST, descriptors, and train-fitted PCA vector for one airfoil."""
        desc = compute_geometric_descriptors(geom.xss, geom.yss, geom.xps, geom.yps)
        cst = fit_cst_airfoil(geom.xss, geom.yss, geom.xps, geom.yps, order=self.cst_order)

        vec = np.concatenate([geom.yss, geom.yps]).reshape(1, -1)
        pca_scores = self.pca_model.transform(self.pca_scaler.transform(vec))[0]

        feat_map: Dict[str, float] = {}
        for k, val in enumerate(cst["w_upper"]):
            feat_map[f"cst_u_{k}"] = float(val)
        for k, val in enumerate(cst["w_lower"]):
            feat_map[f"cst_l_{k}"] = float(val)
        feat_map["cst_y_te_upper"] = float(cst["y_te_upper"])
        feat_map["cst_y_te_lower"] = float(cst["y_te_lower"])
        for k, val in enumerate(pca_scores):
            feat_map[f"pca_{k}"] = float(val)
        for col in DESCRIPTOR_COLS:
            feat_map[col] = float(desc[col])

        return {
            "feature_map": feat_map,
            "descriptors": desc,
            "cst_recon_rmse": float(cst["reconstruction_rmse"]),
        }

    def check_domain_warnings(
        self,
        geom_info: Dict[str, Any],
        alphas: np.ndarray,
        reynolds: float,
        ncrit: float,
    ) -> List[str]:
        """Check whether geometry or flow conditions lie outside core training coverage."""
        warnings: List[str] = []
        if reynolds < 50000.0 or reynolds > 1_000_000.0:
            warnings.append(
                f"Reynolds number Re={reynolds:,.0f} is outside core training range [50,000, 1,000,000]."
            )
        if ncrit < 5.0 or ncrit > 9.0:
            warnings.append(
                f"Ncrit={ncrit:g} is outside core training values [5.0, 9.0]."
            )
        if float(np.min(alphas)) < -18.0 or float(np.max(alphas)) > 20.0:
            warnings.append("Requested angle of attack extends into deep post-stall / extreme alpha where XFOIL labels are sparse.")
        t_c = geom_info["descriptors"]["max_thickness_c"]
        if t_c < 0.03 or t_c > 0.30:
            warnings.append(f"Airfoil thickness t/c={t_c*100:.1f}% is in the extreme tail of dataset geometries.")
        if geom_info["cst_recon_rmse"] > 2e-3:
            warnings.append(
                f"CST order-{self.cst_order} reconstruction RMSE={geom_info['cst_recon_rmse']:.2e} is elevated; shape fidelity may be reduced."
            )
        return warnings

    def predict_polar(
        self,
        geom: AirfoilGeometry,
        alphas: np.ndarray,
        reynolds: float = 500000.0,
        ncrit: float = 9.0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Predict Cl, Cd, Cm, and L/D across a sweep of angles of attack."""
        alphas = np.asarray(alphas, dtype=np.float64)
        if alphas.ndim != 1 or alphas.size == 0:
            raise ValueError("alphas must be a non-empty 1D array.")
        if reynolds <= 0.0:
            raise ValueError("Reynolds number must be positive.")

        geom_info = self.featurize_geometry(geom)
        fmap = geom_info["feature_map"]
        log10_re = float(np.log10(reynolds))

        n = len(alphas)
        rows = np.zeros((n, len(self.feature_cols)), dtype=np.float32)
        for j, col in enumerate(self.feature_cols):
            if col == "alpha":
                rows[:, j] = alphas.astype(np.float32)
            elif col == "log10_Re":
                rows[:, j] = log10_re
            elif col == "Ncrit":
                rows[:, j] = float(ncrit)
            else:
                rows[:, j] = float(fmap[col])

        X_scaled = self.x_scaler.transform(rows).astype(np.float32)
        with torch.no_grad():
            pred_scaled = self.model(torch.from_numpy(X_scaled).to(self.device)).cpu().numpy()
        pred_phys = scaled_to_physical_targets(pred_scaled, self.y_scaler)

        df = pd.DataFrame(
            {
                "alpha": alphas,
                "Re": float(reynolds),
                "Ncrit": float(ncrit),
                "Cl_pred": pred_phys[:, 0],
                "Cd_pred": pred_phys[:, 1],
                "Cm_pred": pred_phys[:, 2],
            }
        )
        df["L_D_pred"] = df["Cl_pred"] / np.clip(df["Cd_pred"], 1e-6, None)

        warnings = self.check_domain_warnings(geom_info, alphas, reynolds, ncrit)
        meta = {
            "airfoil_name": geom.name,
            "descriptors": geom_info["descriptors"],
            "cst_recon_rmse": geom_info["cst_recon_rmse"],
            "warnings": warnings,
        }
        return df, meta

    def load_dataset_airfoil(self, file_stem: str) -> AirfoilGeometry:
        """Load geometry coordinates for a dataset airfoil by file_stem."""
        npz = np.load(self._processed_dir / "airfoil_geometries.npz", allow_pickle=True)
        stems = [str(s) for s in npz["file_stems"]]
        if file_stem not in stems:
            raise KeyError(f"Airfoil '{file_stem}' not found in dataset.")
        idx = stems.index(file_stem)
        return AirfoilGeometry(
            name=str(npz["airfoil_names"][idx]),
            xss=npz["xss"][idx],
            yss=npz["yss"][idx],
            xps=npz["xps"][idx],
            yps=npz["yps"][idx],
        )
