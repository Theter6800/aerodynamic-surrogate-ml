"""Geometry validation and airfoil shape diagnostics.

Inspects airfoil coordinates (suction and pressure surfaces) in a strictly
read-only manner without overwriting or permanently transforming raw files.
Computes geometric descriptors, checks coordinate ordering, LE/TE bounds,
chord normalization, surface separation, duplicate points, and near-duplicate
airfoil geometries across the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase1_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_single_airfoil_geometry(
    airfoil_name: str,
    xss: np.ndarray,
    yss: np.ndarray,
    xps: np.ndarray,
    yps: np.ndarray,
    expected_chord: float = 1.0,
    chord_tolerance: float = 0.02,
    le_x_tolerance: float = 0.02,
    te_x_tolerance: float = 0.02,
    duplicate_coord_tol: float = 1e-9,
) -> Dict[str, Any]:
    """Validate coordinate quality and compute geometric descriptors for one airfoil."""
    xss = np.asarray(xss, dtype=np.float64)
    yss = np.asarray(yss, dtype=np.float64)
    xps = np.asarray(xps, dtype=np.float64)
    yps = np.asarray(yps, dtype=np.float64)

    if any(arr.ndim != 1 or arr.size < 3 for arr in (xss, yss, xps, yps)):
        raise ValueError(f"Invalid coordinate dimensions for {airfoil_name}")
    if xss.size != yss.size or xps.size != yps.size:
        raise ValueError(f"Mismatched x/y array lengths for {airfoil_name}")
    if not (
        np.all(np.isfinite(xss))
        and np.all(np.isfinite(yss))
        and np.all(np.isfinite(xps))
        and np.all(np.isfinite(yps))
    ):
        raise ValueError(f"Non-finite coordinates found in {airfoil_name}")

    dx_ss = np.diff(xss)
    dx_ps = np.diff(xps)
    ss_strictly_increasing = bool(np.all(dx_ss > 0))
    ps_strictly_increasing = bool(np.all(dx_ps > 0))
    ss_monotonic_inc = bool(np.all(dx_ss >= -1e-12))
    ps_monotonic_inc = bool(np.all(dx_ps >= -1e-12))

    # Duplicate coordinate points within a surface
    ss_pts = np.column_stack([xss, yss])
    ps_pts = np.column_stack([xps, yps])
    dup_ss = int(np.sum(np.linalg.norm(np.diff(ss_pts, axis=0), axis=1) < duplicate_coord_tol))
    dup_ps = int(np.sum(np.linalg.norm(np.diff(ps_pts, axis=0), axis=1) < duplicate_coord_tol))

    x_min = float(min(xss.min(), xps.min()))
    x_max = float(max(xss.max(), xps.max()))
    chord = x_max - x_min

    le_gap = float(np.hypot(xss[0] - xps[0], yss[0] - yps[0]))
    te_gap = float(yss[-1] - yps[-1])
    te_x_diff = float(abs(xss[-1] - xps[-1]))

    # Common grid comparison when grids align; otherwise interpolate onto xss
    if xss.shape == xps.shape and np.allclose(xss, xps, atol=1e-7):
        x_eval = xss
        y_upper = yss
        y_lower = yps
    else:
        x_eval = np.linspace(max(xss.min(), xps.min()), min(xss.max(), xps.max()), 100)
        y_upper = np.interp(x_eval, xss, yss)
        y_lower = np.interp(x_eval, xps, yps)

    thickness = y_upper - y_lower
    camber = 0.5 * (y_upper + y_lower)

    # Ignore small numerical crossing right at LE/TE endpoints for crossing check
    interior = slice(1, -1) if len(x_eval) > 4 else slice(None)
    min_interior_thickness = float(np.min(thickness[interior]))
    has_surface_crossing = min_interior_thickness < -1e-5
    upper_above_lower = bool(np.mean(thickness) > 0)

    max_thickness = float(np.max(thickness))
    max_thickness_idx = int(np.argmax(thickness))
    x_max_thickness = float(x_eval[max_thickness_idx])

    abs_camber = np.abs(camber)
    max_camber_idx = int(np.argmax(abs_camber))
    max_camber = float(camber[max_camber_idx])
    x_max_camber = float(x_eval[max_camber_idx])

    chord_normalized = bool(
        abs(x_min) <= le_x_tolerance
        and abs(x_max - expected_chord) <= te_x_tolerance
        and abs(chord - expected_chord) <= chord_tolerance
    )

    is_malformed = bool(
        not ss_monotonic_inc
        or not ps_monotonic_inc
        or not chord_normalized
        or has_surface_crossing
        or not upper_above_lower
        or max_thickness <= 0.005
    )

    return {
        "airfoil_name": airfoil_name,
        "n_ss": int(xss.size),
        "n_ps": int(xps.size),
        "ss_strictly_increasing": ss_strictly_increasing,
        "ps_strictly_increasing": ps_strictly_increasing,
        "dup_points_ss": dup_ss,
        "dup_points_ps": dup_ps,
        "x_min": x_min,
        "x_max": x_max,
        "chord": chord,
        "chord_normalized": chord_normalized,
        "y_min": float(min(yss.min(), yps.min())),
        "y_max": float(max(yss.max(), yps.max())),
        "le_gap": le_gap,
        "te_gap": te_gap,
        "te_x_diff": te_x_diff,
        "upper_above_lower": upper_above_lower,
        "min_interior_thickness": min_interior_thickness,
        "has_surface_crossing": has_surface_crossing,
        "max_thickness_c": max_thickness,
        "x_max_thickness_c": x_max_thickness,
        "max_camber_c": max_camber,
        "abs_max_camber_c": float(abs_camber[max_camber_idx]),
        "x_max_camber_c": x_max_camber,
        "is_malformed": is_malformed,
    }


def detect_duplicate_geometries(
    names: List[str],
    geometry_vectors: np.ndarray,
    near_dup_l2_threshold: float = 1e-3,
) -> Dict[str, Any]:
    """Detect exact and near-duplicate airfoil geometry vectors."""
    if len(names) == 0:
        return {"exact_duplicate_groups": [], "near_duplicate_pairs": []}

    # Exact duplicates via rounded byte hash (to 1e-12)
    hash_map: Dict[str, List[str]] = {}
    for name, vec in zip(names, geometry_vectors):
        rounded = np.round(vec, 12).tobytes()
        h = hashlib.sha256(rounded).hexdigest()
        hash_map.setdefault(h, []).append(name)

    exact_groups = [grp for grp in hash_map.values() if len(grp) > 1]

    # Pairwise RMS L2 distance across standardized shape vectors
    # Shape vector length D (e.g. 200); use RMS per point = ||v_i - v_j||_2 / sqrt(D)
    n = geometry_vectors.shape[0]
    dim = geometry_vectors.shape[1]
    norms_sq = np.sum(geometry_vectors ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, norms_sq + norms_sq.T - 2.0 * (geometry_vectors @ geometry_vectors.T))
    rms_dist = np.sqrt(dist_sq / float(dim))

    near_pairs: List[Dict[str, Any]] = []
    upper_i, upper_j = np.where(np.triu(rms_dist < near_dup_l2_threshold, k=1))
    for i, j in zip(upper_i.tolist(), upper_j.tolist()):
        near_pairs.append(
            {
                "airfoil_a": names[i],
                "airfoil_b": names[j],
                "rms_y_diff": float(rms_dist[i, j]),
                "max_abs_y_diff": float(np.max(np.abs(geometry_vectors[i] - geometry_vectors[j]))),
            }
        )

    near_pairs.sort(key=lambda d: d["rms_y_diff"])
    return {
        "n_airfoils_checked": n,
        "vector_dim": dim,
        "exact_duplicate_groups": exact_groups,
        "n_exact_duplicate_groups": len(exact_groups),
        "near_duplicate_threshold_rms": near_dup_l2_threshold,
        "n_near_duplicate_pairs": len(near_pairs),
        "near_duplicate_pairs": near_pairs,
    }


def run_geometry_validation(
    extracted_dir: Path,
    interim_dir: Path,
    metrics_dir: Path,
    expected_chord: float = 1.0,
    chord_tolerance: float = 0.02,
    le_x_tolerance: float = 0.02,
    te_x_tolerance: float = 0.02,
    duplicate_coord_tol: float = 1e-9,
    near_dup_l2_threshold: float = 1e-3,
) -> Dict[str, Any]:
    """Validate geometries across all JSON files and persist diagnostics."""
    json_files = sorted(extracted_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found under {extracted_dir}")

    records: List[Dict[str, Any]] = []
    shape_names: List[str] = []
    shape_vectors: List[np.ndarray] = []
    validation_errors: List[Dict[str, str]] = []

    common_x = np.linspace(0.0, 1.0, 100)

    for jf in tqdm(json_files, desc="Validating geometries", unit="airfoil"):
        with jf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        name = str(data.get("name", jf.stem))
        try:
            xss = np.asarray(data["xss"], dtype=np.float64)
            yss = np.asarray(data["yss"], dtype=np.float64)
            xps = np.asarray(data["xps"], dtype=np.float64)
            yps = np.asarray(data["yps"], dtype=np.float64)

            diag = validate_single_airfoil_geometry(
                airfoil_name=name,
                xss=xss,
                yss=yss,
                xps=xps,
                yps=yps,
                expected_chord=expected_chord,
                chord_tolerance=chord_tolerance,
                le_x_tolerance=le_x_tolerance,
                te_x_tolerance=te_x_tolerance,
                duplicate_coord_tol=duplicate_coord_tol,
            )
            diag["file_stem"] = jf.stem
            records.append(diag)

            # Resample onto common_x strictly in memory for duplicate comparison
            yss_u = np.interp(common_x, xss, yss)
            yps_u = np.interp(common_x, xps, yps)
            shape_names.append(name)
            shape_vectors.append(np.concatenate([yss_u, yps_u]))
        except Exception as exc:  # noqa: BLE001
            validation_errors.append({"airfoil_name": name, "error": str(exc)})

    geom_df = pd.DataFrame(records)
    interim_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    geom_df.to_csv(interim_dir / "geometry_validation.csv", index=False)

    vec_matrix = np.vstack(shape_vectors) if shape_vectors else np.empty((0, 200))
    dup_report = detect_duplicate_geometries(
        shape_names,
        vec_matrix,
        near_dup_l2_threshold=near_dup_l2_threshold,
    )

    summary = {
        "n_airfoils_validated": int(len(geom_df)),
        "n_validation_errors": len(validation_errors),
        "validation_errors": validation_errors,
        "checks": {
            "ss_strictly_increasing_count": int(geom_df["ss_strictly_increasing"].sum()),
            "ps_strictly_increasing_count": int(geom_df["ps_strictly_increasing"].sum()),
            "chord_normalized_count": int(geom_df["chord_normalized"].sum()),
            "upper_above_lower_count": int(geom_df["upper_above_lower"].sum()),
            "has_surface_crossing_count": int(geom_df["has_surface_crossing"].sum()),
            "total_duplicate_points_ss": int(geom_df["dup_points_ss"].sum()),
            "total_duplicate_points_ps": int(geom_df["dup_points_ps"].sum()),
            "malformed_count": int(geom_df["is_malformed"].sum()),
        },
        "malformed_airfoils": geom_df.loc[geom_df["is_malformed"], ["airfoil_name", "chord", "min_interior_thickness", "te_gap", "max_thickness_c"]].to_dict(orient="records"),
        "surface_crossing_airfoils": geom_df.loc[geom_df["has_surface_crossing"], ["airfoil_name", "min_interior_thickness", "te_gap", "max_thickness_c"]].to_dict(orient="records"),
        "descriptor_ranges": {
            col: {
                "min": float(geom_df[col].min()),
                "median": float(geom_df[col].median()),
                "max": float(geom_df[col].max()),
            }
            for col in ("chord", "le_gap", "te_gap", "max_thickness_c", "x_max_thickness_c", "max_camber_c", "x_max_camber_c")
        },
        "duplicate_geometries": dup_report,
    }

    with (metrics_dir / "geometry_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate airfoil geometries in the NASA Airfoil Learning dataset.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(args.config)
    val_cfg = cfg["validation"]

    summary = run_geometry_validation(
        extracted_dir=root / cfg["dataset"]["extracted_dir"],
        interim_dir=root / cfg["dataset"]["interim_dir"],
        metrics_dir=root / cfg["outputs"]["metrics_dir"],
        expected_chord=val_cfg["expected_chord"],
        chord_tolerance=val_cfg["chord_tolerance"],
        le_x_tolerance=val_cfg["le_x_tolerance"],
        te_x_tolerance=val_cfg["te_x_tolerance"],
        duplicate_coord_tol=val_cfg["duplicate_coord_tol"],
        near_dup_l2_threshold=val_cfg["near_duplicate_l2_threshold"],
    )
    # Print compact version without huge list if many near-duplicates
    compact = dict(summary)
    if len(compact["duplicate_geometries"].get("near_duplicate_pairs", [])) > 20:
        compact["duplicate_geometries"] = dict(compact["duplicate_geometries"])
        compact["duplicate_geometries"]["near_duplicate_pairs_preview"] = compact["duplicate_geometries"]["near_duplicate_pairs"][:20]
        del compact["duplicate_geometries"]["near_duplicate_pairs"]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
