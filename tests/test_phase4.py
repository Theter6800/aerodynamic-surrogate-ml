"""End-to-end Phase 4 tests for surrogate inference, NACA generator,
Selig/Lednicer .dat parsing, domain warnings, and Streamlit app integrity.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import get_project_root
from src.models.predict import (
    AirfoilSurrogatePredictor,
    generate_naca4_airfoil,
    parse_airfoil_dat_text,
)


ROOT = get_project_root()


@pytest.fixture(scope="module")
def predictor() -> AirfoilSurrogatePredictor:
    return AirfoilSurrogatePredictor(root=ROOT)


def test_naca0012_symmetry_and_naca2412_camber_physics(predictor: AirfoilSurrogatePredictor) -> None:
    """Verify aerodynamic sanity on classic NACA 0012 (symmetric) and NACA 2412 (cambered)."""
    alphas = np.array([-4.0, 0.0, 4.0, 8.0, 12.0])

    n0012 = generate_naca4_airfoil("0012")
    df_0012, meta_0012 = predictor.predict_polar(n0012, alphas, reynolds=500_000.0, ncrit=9.0)
    assert meta_0012["cst_recon_rmse"] < 2e-4
    assert meta_0012["warnings"] == []
    # At alpha=0 on symmetric NACA 0012, Cl and Cm should be close to zero
    row0 = df_0012[df_0012["alpha"] == 0.0].iloc[0]
    assert abs(row0["Cl_pred"]) < 0.05
    assert abs(row0["Cm_pred"]) < 0.02
    assert (df_0012["Cd_pred"] > 0.0).all()
    assert df_0012.loc[df_0012["alpha"] == 8.0, "Cl_pred"].iloc[0] > 0.7

    n2412 = generate_naca4_airfoil("2412")
    df_2412, _ = predictor.predict_polar(n2412, alphas, reynolds=500_000.0, ncrit=9.0)
    row0_cam = df_2412[df_2412["alpha"] == 0.0].iloc[0]
    # Positive camber produces positive zero-alpha lift and negative Cm0
    assert row0_cam["Cl_pred"] > 0.15
    assert row0_cam["Cm_pred"] < -0.02


def test_selig_dat_parsing_and_chord_normalization(predictor: AirfoilSurrogatePredictor) -> None:
    """Verify Selig .dat parsing normalizes unscaled coordinates (0..100) cleanly."""
    n2412 = generate_naca4_airfoil("2412", n_points=60)
    # Build Selig TE -> LE -> TE block scaled by 100 and shifted by +10
    up_rev_x = n2412.xss[::-1] * 100.0 + 10.0
    up_rev_y = n2412.yss[::-1] * 100.0
    lo_x = n2412.xps[1:] * 100.0 + 10.0
    lo_y = n2412.yps[1:] * 100.0

    lines = ["NACA 2412 SCALED TEST"]
    for x, y in zip(up_rev_x, up_rev_y):
        lines.append(f"{x:.6f} {y:.6f}")
    for x, y in zip(lo_x, lo_y):
        lines.append(f"{x:.6f} {y:.6f}")
    raw_text = "\n".join(lines)

    parsed = parse_airfoil_dat_text(raw_text)
    assert np.isclose(parsed.xss[0], 0.0)
    assert np.isclose(parsed.xss[-1], 1.0)
    df, _ = predictor.predict_polar(parsed, np.array([0.0, 5.0]), reynolds=500_000.0, ncrit=9.0)
    assert df.shape == (2, 7)
    assert np.all(np.isfinite(df.to_numpy()))


def test_invalid_dat_and_ood_warnings(predictor: AirfoilSurrogatePredictor) -> None:
    """Verify invalid coordinate inputs raise ValueError and OOD flow triggers warnings."""
    with pytest.raises(ValueError):
        parse_airfoil_dat_text("TOO SHORT\n0.0 0.0\n1.0 0.0\n")

    with pytest.raises(ValueError):
        generate_naca4_airfoil("abc")

    n0012 = generate_naca4_airfoil("0012")
    _, meta_ood = predictor.predict_polar(n0012, np.array([0.0, 22.0]), reynolds=5_000_000.0, ncrit=1.0)
    assert len(meta_ood["warnings"]) >= 3


def test_unseen_test_airfoil_lookup_agreement(predictor: AirfoilSurrogatePredictor) -> None:
    """Verify dataset lookup on a held-out test airfoil closely matches XFOIL truth."""
    splits = pd.read_csv(ROOT / "data" / "processed" / "airfoil_splits.csv")
    test_stem = str(splits.loc[splits["split"] == "test", "file_stem"].iloc[0])

    geom = predictor.load_dataset_airfoil(test_stem)
    polars = pd.read_parquet(
        ROOT / "data" / "processed" / "polars_core.parquet",
        filters=[("file_stem", "==", test_stem)],
    )
    sub = polars[np.isclose(polars["Re"], 500_000.0) & np.isclose(polars["Ncrit"], 9.0)].sort_values("alpha")
    if sub.empty:
        re_pick = float(polars["Re"].iloc[0])
        nc_pick = float(polars["Ncrit"].iloc[0])
        sub = polars[np.isclose(polars["Re"], re_pick) & np.isclose(polars["Ncrit"], nc_pick)].sort_values("alpha")
    else:
        re_pick, nc_pick = 500_000.0, 9.0

    pred_df, _ = predictor.predict_polar(geom, sub["alpha"].to_numpy(), reynolds=re_pick, ncrit=nc_pick)
    cl_mae = float(np.mean(np.abs(pred_df["Cl_pred"].to_numpy() - sub["Cl"].to_numpy())))
    assert cl_mae < 0.15


def test_streamlit_app_module_imports_cleanly() -> None:
    """Verify app.py compiles and imports helper functions without syntax/import errors."""
    spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")
    assert hasattr(mod, "load_predictor")
