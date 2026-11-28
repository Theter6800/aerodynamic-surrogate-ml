"""Automated Phase 2 tests verifying leak-free splitting, CST & descriptor accuracy,
train-only preprocessing invariance, and baseline prediction integrity.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.split import compute_geometry_clusters
from src.evaluation.metrics import compute_aerodynamic_metrics
from src.features.build_features import get_feature_columns, get_project_root, load_phase2_config
from src.geometry.parameterize import (
    compute_geometric_descriptors,
    fit_cst_airfoil,
    reconstruct_cst_surface,
)


ROOT = get_project_root()
CFG = load_phase2_config()
PROCESSED_DIR = ROOT / CFG["paths"]["processed_dir"]
MODELS_DIR = ROOT / CFG["paths"]["models_dir"]
METRICS_DIR = ROOT / CFG["paths"]["metrics_dir"]


def _naca_0012(n: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, n)
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    return x, yt, x, -yt


def test_leak_free_splits_and_cluster_integrity() -> None:
    """Verify zero airfoil and near-duplicate cluster overlap across train, val, and test."""
    splits_path = PROCESSED_DIR / "airfoil_splits.csv"
    assert splits_path.exists(), "Run src.data.split before testing"
    df = pd.read_csv(splits_path)

    assert set(df["split"].unique()) == {"train", "val", "test"}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(df.loc[df["split"] == a, "file_stem"]).isdisjoint(
            set(df.loc[df["split"] == b, "file_stem"])
        )
        assert set(df.loc[df["split"] == a, "cluster_id"]).isdisjoint(
            set(df.loc[df["split"] == b, "cluster_id"])
        )

    # Confirm near-duplicate pairs from Phase 1 summary are co-located in the same split
    with (METRICS_DIR / "split_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["zero_leakage_verified"] is True
    assert len(summary["multi_airfoil_clusters"]) >= 1
    for grp in summary["multi_airfoil_clusters"]:
        splits_in_grp = df.loc[df["file_stem"].isin(grp), "split"].unique()
        assert len(splits_in_grp) == 1, f"Near-duplicate cluster split across partitions: {grp}"


def test_core_and_ood_flow_separation() -> None:
    """Verify core parquet contains only the dense 10-regime Re x Ncrit grid."""
    core_df = pd.read_parquet(PROCESSED_DIR / "polars_core.parquet", columns=["Re", "Ncrit"])
    ood_df = pd.read_parquet(PROCESSED_DIR / "polars_ood_flow.parquet", columns=["Re", "Ncrit"])
    assert len(core_df) > 700_000
    assert len(ood_df) > 0
    assert set(np.round(core_df["Re"].unique(), 1)) == {50000.0, 100000.0, 200000.0, 500000.0, 1000000.0}
    assert set(np.round(core_df["Ncrit"].unique(), 1)) == {5.0, 9.0}


def test_geometry_clustering_connects_near_duplicates() -> None:
    """Verify connected-component clustering groups transitive near-duplicate pairs."""
    v1 = np.zeros(200)
    v2 = v1 + 5e-4
    v3 = v2 + 5e-4  # transitive link to v2
    v4 = v1 + 0.05  # distinct airfoil
    cids, multi = compute_geometry_clusters(["a", "b", "c", "d"], np.vstack([v1, v2, v3, v4]), rms_threshold=1e-3)
    assert cids[0] == cids[1] == cids[2]
    assert cids[3] != cids[0]
    assert len(multi) == 1


def test_cst_reconstruction_and_descriptors_naca0012() -> None:
    """Verify CST reconstruction fidelity and physical descriptors on NACA 0012."""
    xss, yss, xps, yps = _naca_0012(100)
    fit = fit_cst_airfoil(xss, yss, xps, yps, order=7)
    assert fit["reconstruction_rmse"] < 1e-4

    yss_hat = reconstruct_cst_surface(xss, fit["w_upper"], fit["y_te_upper"])
    yps_hat = reconstruct_cst_surface(xps, fit["w_lower"], fit["y_te_lower"])
    assert np.allclose(yss, yss_hat, atol=5e-4)
    assert np.allclose(yps, yps_hat, atol=5e-4)

    desc = compute_geometric_descriptors(xss, yss, xps, yps)
    assert abs(desc["max_thickness_c"] - 0.12) < 0.002
    assert abs(desc["x_max_thickness_c"] - 0.30) < 0.02
    assert abs(desc["max_camber_c"]) < 1e-6
    assert 0.01 < desc["le_radius_est"] < 0.025  # NACA 0012 theoretical R_LE = 1.1019 * 0.12^2 = 0.01587


def test_train_only_pca_and_feature_table_integrity() -> None:
    """Verify PCA and CST features contain no NaNs and match expected dimensions."""
    af_feat = pd.read_parquet(PROCESSED_DIR / "airfoil_features.parquet")
    assert len(af_feat) == 818
    assert not af_feat.isna().any().any()

    cst_cols = get_feature_columns(af_feat, "cst_descriptors")
    pca_cols = get_feature_columns(af_feat, "pca_descriptors")
    desc_cols = get_feature_columns(af_feat, "descriptors")
    assert len(desc_cols) == 17  # 14 descriptors + 3 flow
    assert len(pca_cols) == 33   # 16 PCA + 14 descriptors + 3 flow
    assert len(cst_cols) == 35   # 16 CST weights + 2 TE + 14 descriptors + 3 flow


def test_validation_results_and_saved_baseline_bundle() -> None:
    """Verify Phase 2 baseline results exist, test set untouched, and saved bundle predicts cleanly."""
    with (METRICS_DIR / "phase2_validation_results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)
    assert res["test_set_touched"] is False
    assert len(res["experiments"]) >= 7

    bundle = joblib.load(MODELS_DIR / "phase2_best_baseline.joblib")
    assert bundle["log_transform_cd"] is True
    assert len(bundle["models"]) == 3

    n_feat = len(bundle["feature_cols"])
    X_dummy = np.zeros((5, n_feat), dtype=np.float32)
    preds = []
    for i, m in enumerate(bundle["models"]):
        p = m.predict(X_dummy)
        if i == 1:
            p = np.power(10.0, p)
        preds.append(p)
    pred_mat = np.column_stack(preds)
    assert pred_mat.shape == (5, 3)
    assert np.all(np.isfinite(pred_mat))
    assert np.all(pred_mat[:, 1] > 0.0)  # positive drag guarantee


def test_metrics_computation_drag_counts() -> None:
    """Verify aerodynamic metrics calculation including drag counts."""
    yt = np.array([[0.5, 0.0100, -0.05], [1.0, 0.0200, -0.08]])
    yp = np.array([[0.55, 0.0110, -0.05], [0.95, 0.0190, -0.08]])
    m = compute_aerodynamic_metrics(yt, yp)
    assert np.isclose(m["Cl"]["mae"], 0.05)
    assert np.isclose(m["Cd"]["drag_counts_mae"], 10.0)
    assert np.isclose(m["Cm"]["mae"], 0.0)
