"""Feature engineering pipeline for Phase 2 aerodynamic surrogate modelling.

Combines airfoil geometry representations (descriptors, CST, train-only PCA)
with flow operating conditions (alpha, log10_Re, Ncrit) while strictly
enforcing train-only fitting for all preprocessing transformations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml

from src.geometry.parameterize import build_airfoil_feature_tables


DESCRIPTOR_COLS = [
    "max_thickness_c",
    "x_max_thickness_c",
    "max_camber_c",
    "x_max_camber_c",
    "thickness_at_25c",
    "thickness_at_50c",
    "thickness_at_75c",
    "camber_at_25c",
    "camber_at_50c",
    "camber_at_75c",
    "le_radius_est",
    "te_gap",
    "te_wedge_angle_deg",
    "area_c2",
]

FLOW_COLS = ["alpha", "log10_Re", "Ncrit"]


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_phase2_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load Phase 2 YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase2_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_and_save_airfoil_features(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute per-airfoil CST, descriptors, and train-only PCA features."""
    root = get_project_root()
    cfg = load_phase2_config(config_path)
    paths = cfg["paths"]
    feat_cfg = cfg["features"]

    processed_dir = root / paths["processed_dir"]
    models_dir = root / paths["models_dir"]
    metrics_dir = root / paths["metrics_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    res = build_airfoil_feature_tables(
        geom_npz_path=str(processed_dir / "airfoil_geometries.npz"),
        splits_csv_path=str(processed_dir / "airfoil_splits.csv"),
        cst_order=feat_cfg["cst_order"],
        pca_n_components=feat_cfg["pca_n_components"],
        seed=cfg["project"]["random_seed"],
    )

    splits_df = pd.read_csv(processed_dir / "airfoil_splits.csv")
    merged = (
        splits_df[["file_stem", "airfoil_name", "cluster_id", "split"]]
        .merge(res["descriptors"], on="file_stem", how="left")
        .merge(res["cst"], on="file_stem", how="left")
        .merge(res["pca"], on="file_stem", how="left")
    )
    feat_path = processed_dir / "airfoil_features.parquet"
    merged.to_parquet(feat_path, index=False)

    joblib.dump(
        {
            "pca_scaler": res["pca_scaler"],
            "pca_model": res["pca_model"],
            "cst_order": feat_cfg["cst_order"],
            "pca_n_components": feat_cfg["pca_n_components"],
        },
        models_dir / "phase2_geometry_transformers.joblib",
    )

    summary = {
        "n_airfoils": int(len(merged)),
        "cst_order": feat_cfg["cst_order"],
        "cst_rmse_summary": res["cst_rmse_summary"],
        "pca_n_components": feat_cfg["pca_n_components"],
        "pca_cumulative_variance_explained": float(np.sum(res["pca_explained_variance_ratio"])),
        "pca_explained_variance_ratio": res["pca_explained_variance_ratio"],
        "airfoil_features_path": str(feat_path.relative_to(root)),
    }
    with (metrics_dir / "geometry_parameterization_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def get_feature_columns(
    airfoil_features_df: pd.DataFrame,
    representation: str,
) -> List[str]:
    """Return ordered geometry + flow feature columns for a chosen representation."""
    cst_cols = [c for c in airfoil_features_df.columns if c.startswith("cst_u_") or c.startswith("cst_l_")] + [
        "cst_y_te_upper",
        "cst_y_te_lower",
    ]
    pca_cols = [c for c in airfoil_features_df.columns if c.startswith("pca_")]

    if representation == "descriptors":
        geom_cols = list(DESCRIPTOR_COLS)
    elif representation == "pca_descriptors":
        geom_cols = pca_cols + list(DESCRIPTOR_COLS)
    elif representation == "cst_descriptors":
        geom_cols = cst_cols + list(DESCRIPTOR_COLS)
    elif representation == "cst_only":
        geom_cols = cst_cols
    else:
        raise ValueError(f"Unknown representation: {representation}")

    return geom_cols + list(FLOW_COLS)


def assemble_split_dataframe(
    polars_df: pd.DataFrame,
    airfoil_features_df: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    """Join polar rows with airfoil geometry features for a single split."""
    af_sub = airfoil_features_df[airfoil_features_df["split"] == split_name].copy()
    joined = polars_df.merge(af_sub, on="file_stem", how="inner", suffixes=("", "_af"))
    joined["log10_Re"] = np.log10(joined["Re"].astype(np.float64)).astype(np.float32)
    return joined


def extract_xy(
    joined_df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: Tuple[str, ...] = ("Cl", "Cd", "Cm"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract float32 feature matrix X and float64 target matrix y."""
    X = joined_df[feature_cols].to_numpy(dtype=np.float32)
    y = joined_df[list(target_cols)].to_numpy(dtype=np.float64)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Build airfoil feature representations for Phase 2.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    summary = build_and_save_airfoil_features(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
