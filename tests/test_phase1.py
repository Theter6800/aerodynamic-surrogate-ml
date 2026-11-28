"""Automated Phase 1 test suite covering dataset availability, parsing,
variable detection, airfoil-to-polar mapping, invalid input handling, and
geometry validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.acquire import get_project_root, load_config
from src.data.inspect_dataset import (
    detect_available_variables,
    discover_dataset_files,
    inspect_airfoil_record,
    parse_airfoil_json,
)
from src.geometry.validate import (
    detect_duplicate_geometries,
    validate_single_airfoil_geometry,
)


ROOT = get_project_root()
CFG = load_config()
ARCHIVE_PATH = ROOT / CFG["dataset"]["raw_dir"] / CFG["dataset"]["archive_filename"]
EXTRACTED_DIR = ROOT / CFG["dataset"]["extracted_dir"]
INTERIM_DIR = ROOT / CFG["dataset"]["interim_dir"]


def _naca_0012_coords(n: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean symmetric NACA 0012 coordinates on [0, 1]."""
    x = np.linspace(0.0, 1.0, n)
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    return x, yt, x, -yt


def test_archive_and_extracted_dataset_available() -> None:
    """Verify raw archive and extracted JSON files are present on disk."""
    assert ARCHIVE_PATH.exists(), f"Missing raw archive: {ARCHIVE_PATH}"
    assert ARCHIVE_PATH.stat().st_size > 1_000_000_000, "Archive size unexpectedly small"
    discovery = discover_dataset_files(EXTRACTED_DIR)
    assert discovery["total_files"] > 0
    assert len(discovery["json_files"]) > 0


def test_geometry_file_parsing_and_mapping(tmp_path: Path) -> None:
    """Verify JSON parsing and airfoil-to-polar mapping on a synthetic record."""
    xss, yss, xps, yps = _naca_0012_coords(50)
    sample = {
        "name": "naca0012-test",
        "xss": xss.tolist(),
        "yss": yss.tolist(),
        "xps": xps.tolist(),
        "yps": yps.tolist(),
        "polars": [
            {
                "alpha": 0.0,
                "Cl": 0.0,
                "Cd": 0.006,
                "Cdp": 0.002,
                "Cm": 0.0,
                "Re": 100000.0,
                "Ncrit": 9.0,
                "Cp_ss": [0.0] * 50,
                "Cp_ps": [0.0] * 50,
            },
            {
                "alpha": 4.0,
                "Cl": 0.44,
                "Cd": 0.008,
                "Cdp": 0.003,
                "Cm": -0.002,
                "Re": 100000.0,
                "Ncrit": 9.0,
                "Cp_ss": [0.0] * 50,
                "Cp_ps": [0.0] * 50,
            },
        ],
    }
    jf = tmp_path / "naca0012-test.json"
    jf.write_text(json.dumps(sample), encoding="utf-8")

    parsed = parse_airfoil_json(jf)
    assert parsed["name"] == "naca0012-test"

    meta, rows = inspect_airfoil_record(jf)
    assert meta["airfoil_name"] == "naca0012-test"
    assert meta["n_xss"] == 50
    assert meta["n_polars"] == 2
    assert len(rows) == 2
    assert all(r["airfoil_name"] == "naca0012-test" for r in rows)
    assert all(r["file_stem"] == "naca0012-test" for r in rows)
    assert [r["alpha"] for r in rows] == [0.0, 4.0]


def test_real_airfoil_to_polar_mapping() -> None:
    """Verify real extracted catalog and polar summary tables align cleanly."""
    catalog_path = INTERIM_DIR / "airfoil_catalog.csv"
    polar_path = INTERIM_DIR / "aerodynamic_polars_summary.csv"
    assert catalog_path.exists(), "Run dataset inspection first to generate airfoil_catalog.csv"
    assert polar_path.exists(), "Run dataset inspection first to generate aerodynamic_polars_summary.csv"

    catalog = pd.read_csv(catalog_path)
    polars = pd.read_csv(polar_path)
    assert len(catalog) > 0
    assert len(polars) > 0

    # Every polar row's file_stem must map to an existing catalog entry
    missing_stems = set(polars["file_stem"]) - set(catalog["file_stem"])
    assert not missing_stems, f"Polars reference missing airfoil stems: {missing_stems}"

    # Verify polar counts match sum of n_polars in catalog
    assert int(catalog["n_polars"].sum()) == len(polars)


def test_required_variable_detection() -> None:
    """Verify required variable detection and absence of Mach number."""
    complete_record = {
        "name": "test",
        "xss": [0.0, 0.5, 1.0],
        "yss": [0.0, 0.06, 0.0],
        "xps": [0.0, 0.5, 1.0],
        "yps": [0.0, -0.06, 0.0],
        "polars": [
            {"alpha": 2.0, "Cl": 0.2, "Cd": 0.01, "Cm": 0.0, "Re": 1e5, "Ncrit": 9.0, "Cp_ss": [0.0], "Cp_ps": [0.0]}
        ],
    }
    res = detect_available_variables([complete_record])
    assert res["missing_coord_vars"] == []
    assert res["missing_polar_vars"] == []
    assert res["mach_available"] is False
    assert res["cp_available"] is True

    incomplete_record = {"name": "bad", "xss": [0.0], "polars": [{"alpha": 0.0}]}
    res_bad = detect_available_variables([incomplete_record])
    assert "yss" in res_bad["missing_coord_vars"]
    assert "Cl" in res_bad["missing_polar_vars"]


def test_invalid_input_handling(tmp_path: Path) -> None:
    """Verify malformed JSON, missing files, and invalid geometry inputs raise clean errors."""
    with pytest.raises(FileNotFoundError):
        parse_airfoil_json(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "list_root.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_airfoil_json(bad_json)

    # NaN coordinate should raise ValueError during geometry validation
    with pytest.raises(ValueError):
        validate_single_airfoil_geometry(
            "nan_af",
            np.array([0.0, np.nan, 1.0]),
            np.array([0.0, 0.05, 0.0]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, -0.05, 0.0]),
        )

    # Mismatched array lengths should raise ValueError
    with pytest.raises(ValueError):
        validate_single_airfoil_geometry(
            "mismatch_af",
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.05]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, -0.05, 0.0]),
        )


def test_geometry_validation_descriptors_and_crossing() -> None:
    """Verify NACA 0012 descriptors and detection of surface-crossing or unnormalized airfoils."""
    xss, yss, xps, yps = _naca_0012_coords(100)
    diag = validate_single_airfoil_geometry("naca0012", xss, yss, xps, yps)
    assert diag["chord_normalized"] is True
    assert diag["ss_strictly_increasing"] is True
    assert diag["ps_strictly_increasing"] is True
    assert diag["has_surface_crossing"] is False
    assert diag["is_malformed"] is False
    assert abs(diag["max_thickness_c"] - 0.12) < 0.005
    assert abs(diag["max_camber_c"]) < 1e-6

    # Crossed surfaces in the interior
    yss_crossed = yss.copy()
    yss_crossed[40:60] = -0.08
    diag_cross = validate_single_airfoil_geometry("crossed", xss, yss_crossed, xps, yps)
    assert diag_cross["has_surface_crossing"] is True
    assert diag_cross["is_malformed"] is True

    # Unnormalized chord
    diag_scale = validate_single_airfoil_geometry("scaled10", xss * 10.0, yss * 10.0, xps * 10.0, yps * 10.0)
    assert diag_scale["chord_normalized"] is False
    assert diag_scale["is_malformed"] is True


def test_duplicate_geometry_detection() -> None:
    """Verify exact and near-duplicate geometry detection."""
    _, yss, _, yps = _naca_0012_coords(100)
    v1 = np.concatenate([yss, yps])
    v2 = v1.copy()
    v3 = v1 + 1e-4  # near duplicate
    v4 = v1 * 1.5   # distinct thicker airfoil

    report = detect_duplicate_geometries(
        ["af1", "af2_exact", "af3_near", "af4_thick"],
        np.vstack([v1, v2, v3, v4]),
        near_dup_l2_threshold=1e-3,
    )
    assert report["n_exact_duplicate_groups"] == 1
    assert set(report["exact_duplicate_groups"][0]) == {"af1", "af2_exact"}
    pair_sets = [{p["airfoil_a"], p["airfoil_b"]} for p in report["near_duplicate_pairs"]]
    assert {"af1", "af3_near"} in pair_sets
    assert {"af1", "af4_thick"} not in pair_sets
