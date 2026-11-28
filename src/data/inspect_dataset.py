"""Dataset inspection utilities for the NASA Airfoil Learning dataset.

Reads raw extracted JSON files in a read-only pass to verify schema,
variable availability, ranges, missing/invalid values, duplicates,
and potentially non-converged or anomalous XFOIL records.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


REQUIRED_POLAR_VARS = ("alpha", "Cl", "Cd", "Cm", "Re", "Ncrit")
REQUIRED_COORD_VARS = ("xss", "yss", "xps", "yps")


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase1_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def discover_dataset_files(extracted_dir: Path) -> Dict[str, Any]:
    """Inspect directory structure and file types inside extracted dataset."""
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted directory does not exist: {extracted_dir}")

    all_files = sorted(p for p in extracted_dir.rglob("*") if p.is_file())
    all_dirs = sorted(p for p in extracted_dir.rglob("*") if p.is_dir())
    ext_counts = Counter(p.suffix.lower() or "(no_ext)" for p in all_files)
    rel_dirs = sorted({str(p.relative_to(extracted_dir)) for p in all_dirs})

    return {
        "extracted_dir": str(extracted_dir),
        "total_files": len(all_files),
        "total_dirs": len(all_dirs),
        "subdirectories": rel_dirs,
        "file_extension_counts": dict(ext_counts),
        "total_bytes": sum(p.stat().st_size for p in all_files),
        "json_files": [p for p in all_files if p.suffix.lower() == ".json"],
    }


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def parse_airfoil_json(json_path: Path) -> Dict[str, Any]:
    """Parse a single airfoil JSON file and validate basic structural integrity."""
    if not json_path.exists():
        raise FileNotFoundError(f"Airfoil JSON file not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {json_path}, got {type(data).__name__}")

    return data


def detect_available_variables(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Inspect top-level and polar-level keys and verify required variables."""
    top_keys: Counter[str] = Counter()
    polar_keys: Counter[str] = Counter()
    for rec in records:
        top_keys.update(rec.keys())
        polars = rec.get("polars", [])
        if isinstance(polars, list):
            for p in polars:
                if isinstance(p, dict):
                    polar_keys.update(p.keys())

    missing_coord_vars = [k for k in REQUIRED_COORD_VARS if k not in top_keys]
    missing_polar_vars = [k for k in REQUIRED_POLAR_VARS if k not in polar_keys]
    mach_keys = [k for k in set(top_keys) | set(polar_keys) if "mach" in k.lower()]

    return {
        "top_level_keys": dict(top_keys),
        "polar_keys": dict(polar_keys),
        "missing_coord_vars": missing_coord_vars,
        "missing_polar_vars": missing_polar_vars,
        "mach_available": len(mach_keys) > 0,
        "mach_keys_found": mach_keys,
        "cp_available": ("Cp_ss" in polar_keys) or ("Cp_ps" in polar_keys),
        "cdp_available": "Cdp" in polar_keys,
    }


def inspect_airfoil_record(
    json_path: Path,
    extreme_cl_abs: float = 3.0,
    extreme_cd_max: float = 0.5,
    extreme_cm_abs: float = 1.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Extract summary metadata and flat aerodynamic polar rows for one airfoil JSON."""
    data = parse_airfoil_json(json_path)
    airfoil_name = str(data.get("name", json_path.stem))

    xss = data.get("xss", [])
    yss = data.get("yss", [])
    xps = data.get("xps", [])
    yps = data.get("yps", [])

    has_coords = all(isinstance(arr, list) and len(arr) > 0 for arr in (xss, yss, xps, yps))
    coord_lens = {
        "n_xss": len(xss) if isinstance(xss, list) else 0,
        "n_yss": len(yss) if isinstance(yss, list) else 0,
        "n_xps": len(xps) if isinstance(xps, list) else 0,
        "n_yps": len(yps) if isinstance(yps, list) else 0,
    }
    coord_non_finite = 0
    if has_coords:
        for arr in (xss, yss, xps, yps):
            coord_non_finite += sum(1 for v in arr if not _is_finite_number(v))

    polars = data.get("polars", [])
    if not isinstance(polars, list):
        polars = []

    polar_rows: List[Dict[str, Any]] = []
    cp_lengths_ss: set[int] = set()
    cp_lengths_ps: set[int] = set()
    cp_non_finite_records = 0
    cp_missing_records = 0

    for idx, p in enumerate(polars):
        if not isinstance(p, dict):
            continue
        cp_ss = p.get("Cp_ss")
        cp_ps = p.get("Cp_ps")
        n_cp_ss = len(cp_ss) if isinstance(cp_ss, list) else 0
        n_cp_ps = len(cp_ps) if isinstance(cp_ps, list) else 0
        if n_cp_ss > 0:
            cp_lengths_ss.add(n_cp_ss)
        if n_cp_ps > 0:
            cp_lengths_ps.add(n_cp_ps)
        if n_cp_ss == 0 or n_cp_ps == 0:
            cp_missing_records += 1
        else:
            if any(not _is_finite_number(v) for v in cp_ss) or any(not _is_finite_number(v) for v in cp_ps):
                cp_non_finite_records += 1

        row: Dict[str, Any] = {
            "file_stem": json_path.stem,
            "airfoil_name": airfoil_name,
            "polar_idx": idx,
            "alpha": p.get("alpha"),
            "Cl": p.get("Cl"),
            "Cd": p.get("Cd"),
            "Cdp": p.get("Cdp"),
            "Cm": p.get("Cm"),
            "Re": p.get("Re"),
            "Ncrit": p.get("Ncrit"),
            "n_cp_ss": n_cp_ss,
            "n_cp_ps": n_cp_ps,
        }
        # Flag any extra unexpected keys (e.g. Mach if ever present)
        if "Mach" in p:
            row["Mach"] = p.get("Mach")

        # Check scalar validity and physical sanity flags (do NOT drop)
        scalar_fields = ("alpha", "Cl", "Cd", "Cm", "Re", "Ncrit")
        has_invalid_scalar = any(not _is_finite_number(row.get(k)) for k in scalar_fields)
        row["has_invalid_scalar"] = has_invalid_scalar

        if not has_invalid_scalar:
            cl = float(row["Cl"])
            cd = float(row["Cd"])
            cm = float(row["Cm"])
            cdp = float(row["Cdp"]) if _is_finite_number(row.get("Cdp")) else np.nan
            re_val = float(row["Re"])
            row["flag_non_positive_cd"] = cd <= 0.0
            row["flag_extreme_cl"] = abs(cl) > extreme_cl_abs
            row["flag_extreme_cd"] = cd > extreme_cd_max
            row["flag_extreme_cm"] = abs(cm) > extreme_cm_abs
            row["flag_cdp_gt_cd"] = bool(not np.isnan(cdp) and cdp > cd + 1e-6)
            row["flag_non_positive_re"] = re_val <= 0.0
        else:
            row["flag_non_positive_cd"] = False
            row["flag_extreme_cl"] = False
            row["flag_extreme_cd"] = False
            row["flag_extreme_cm"] = False
            row["flag_cdp_gt_cd"] = False
            row["flag_non_positive_re"] = False

        polar_rows.append(row)

    airfoil_meta = {
        "file_name": json_path.name,
        "file_stem": json_path.stem,
        "airfoil_name": airfoil_name,
        "file_size_bytes": json_path.stat().st_size,
        "top_keys": sorted(data.keys()),
        "polar_keys": sorted({k for p in polars if isinstance(p, dict) for k in p.keys()}),
        "has_coords": has_coords,
        **coord_lens,
        "coord_non_finite": coord_non_finite,
        "n_polars": len(polars),
        "cp_lengths_ss": sorted(cp_lengths_ss),
        "cp_lengths_ps": sorted(cp_lengths_ps),
        "cp_missing_records": cp_missing_records,
        "cp_non_finite_records": cp_non_finite_records,
    }
    return airfoil_meta, polar_rows


def summarize_dataset(
    extracted_dir: Path,
    interim_dir: Path,
    metrics_dir: Path,
    extreme_cl_abs: float = 3.0,
    extreme_cd_max: float = 0.5,
    extreme_cm_abs: float = 1.0,
) -> Dict[str, Any]:
    """Run full Phase 1 Task 3 inspection across all JSON files and persist compact tables."""
    discovery = discover_dataset_files(extracted_dir)
    json_files: List[Path] = discovery["json_files"]
    if not json_files:
        raise FileNotFoundError(f"No JSON files found under {extracted_dir}")

    airfoil_metas: List[Dict[str, Any]] = []
    all_polar_rows: List[Dict[str, Any]] = []
    parse_errors: List[Dict[str, str]] = []
    top_key_counter: Counter[str] = Counter()
    polar_key_counter: Counter[str] = Counter()

    for jf in tqdm(json_files, desc="Inspecting airfoil JSONs", unit="file"):
        try:
            meta, rows = inspect_airfoil_record(
                jf,
                extreme_cl_abs=extreme_cl_abs,
                extreme_cd_max=extreme_cd_max,
                extreme_cm_abs=extreme_cm_abs,
            )
            airfoil_metas.append(meta)
            all_polar_rows.extend(rows)
            top_key_counter.update(meta["top_keys"])
            polar_key_counter.update(meta["polar_keys"])
        except Exception as exc:  # noqa: BLE001
            parse_errors.append({"file": str(jf.name), "error": str(exc)})

    meta_df = pd.DataFrame(airfoil_metas)
    polar_df = pd.DataFrame(all_polar_rows)

    interim_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    meta_df.to_csv(interim_dir / "airfoil_catalog.csv", index=False)
    # Save compact polar table (without Cp vectors) to CSV/parquet for fast reuse in Phase 1 plots & tests
    polar_df.to_csv(interim_dir / "aerodynamic_polars_summary.csv", index=False)

    # Numeric ranges
    numeric_cols = ["alpha", "Cl", "Cd", "Cdp", "Cm", "Re", "Ncrit"]
    ranges: Dict[str, Dict[str, Any]] = {}
    for col in numeric_cols:
        if col in polar_df.columns:
            series = pd.to_numeric(polar_df[col], errors="coerce")
            valid = series.dropna()
            ranges[col] = {
                "count_valid": int(len(valid)),
                "count_missing_or_nan": int(len(series) - len(valid)),
                "count_inf": int(np.isinf(valid).sum()) if len(valid) else 0,
                "min": float(valid.min()) if len(valid) else None,
                "p01": float(valid.quantile(0.01)) if len(valid) else None,
                "median": float(valid.median()) if len(valid) else None,
                "mean": float(valid.mean()) if len(valid) else None,
                "p99": float(valid.quantile(0.99)) if len(valid) else None,
                "max": float(valid.max()) if len(valid) else None,
                "n_unique": int(valid.nunique()) if len(valid) else 0,
            }

    unique_re = sorted(pd.to_numeric(polar_df["Re"], errors="coerce").dropna().unique().tolist()) if not polar_df.empty else []
    unique_ncrit = sorted(pd.to_numeric(polar_df["Ncrit"], errors="coerce").dropna().unique().tolist()) if not polar_df.empty else []
    unique_op_conds = (
        int(polar_df[["Re", "Ncrit"]].drop_duplicates().shape[0])
        if {"Re", "Ncrit"}.issubset(polar_df.columns) and not polar_df.empty
        else 0
    )
    unique_op_conds_with_alpha = (
        int(polar_df[["Re", "Ncrit", "alpha"]].drop_duplicates().shape[0])
        if {"Re", "Ncrit", "alpha"}.issubset(polar_df.columns) and not polar_df.empty
        else 0
    )

    # Duplicate records within same airfoil & operating condition
    dup_key_cols = ["file_stem", "Re", "Ncrit", "alpha"]
    dup_op_count = (
        int(polar_df.duplicated(subset=dup_key_cols).sum())
        if all(c in polar_df.columns for c in dup_key_cols) and not polar_df.empty
        else 0
    )
    exact_dup_cols = ["file_stem", "Re", "Ncrit", "alpha", "Cl", "Cd", "Cm"]
    exact_dup_count = (
        int(polar_df.duplicated(subset=exact_dup_cols).sum())
        if all(c in polar_df.columns for c in exact_dup_cols) and not polar_df.empty
        else 0
    )

    # Anomaly counts
    anomaly_cols = [
        "has_invalid_scalar",
        "flag_non_positive_cd",
        "flag_extreme_cl",
        "flag_extreme_cd",
        "flag_extreme_cm",
        "flag_cdp_gt_cd",
        "flag_non_positive_re",
    ]
    anomaly_counts = {c: int(polar_df[c].sum()) if c in polar_df.columns else 0 for c in anomaly_cols}

    # Check naming conventions & missing geometries
    airfoils_zero_polars = int((meta_df["n_polars"] == 0).sum()) if not meta_df.empty else 0
    airfoils_missing_coords = int((~meta_df["has_coords"]).sum()) if not meta_df.empty else 0
    duplicate_airfoil_names = int(meta_df["airfoil_name"].duplicated().sum()) if not meta_df.empty else 0

    summary = {
        "archive_directory_structure": {
            "subdirectories": discovery["subdirectories"],
            "total_files": discovery["total_files"],
            "file_extension_counts": discovery["file_extension_counts"],
            "total_uncompressed_bytes": discovery["total_bytes"],
        },
        "counts": {
            "json_files_total": len(json_files),
            "json_files_parsed": len(airfoil_metas),
            "parse_errors": len(parse_errors),
            "unique_airfoil_names": int(meta_df["airfoil_name"].nunique()) if not meta_df.empty else 0,
            "duplicate_airfoil_names": duplicate_airfoil_names,
            "airfoils_with_zero_polars": airfoils_zero_polars,
            "airfoils_missing_coords": airfoils_missing_coords,
            "total_aerodynamic_records": int(len(polar_df)),
            "unique_re_values": len(unique_re),
            "re_values": unique_re,
            "unique_ncrit_values": len(unique_ncrit),
            "ncrit_values": unique_ncrit,
            "unique_flow_regimes_re_ncrit": unique_op_conds,
            "unique_re_ncrit_alpha_combinations": unique_op_conds_with_alpha,
        },
        "schema_and_variables": {
            "top_level_keys_file_counts": dict(top_key_counter),
            "polar_keys_file_counts": dict(polar_key_counter),
            "mach_available": any("mach" in k.lower() for k in set(top_key_counter) | set(polar_key_counter)),
            "cp_available": ("Cp_ss" in polar_key_counter) or ("Cp_ps" in polar_key_counter),
            "cdp_available": "Cdp" in polar_key_counter,
        },
        "geometry_point_counts": {
            "n_xss_unique": sorted(meta_df["n_xss"].unique().tolist()) if not meta_df.empty else [],
            "n_yss_unique": sorted(meta_df["n_yss"].unique().tolist()) if not meta_df.empty else [],
            "n_xps_unique": sorted(meta_df["n_xps"].unique().tolist()) if not meta_df.empty else [],
            "n_yps_unique": sorted(meta_df["n_yps"].unique().tolist()) if not meta_df.empty else [],
            "coord_non_finite_total": int(meta_df["coord_non_finite"].sum()) if not meta_df.empty else 0,
        },
        "cp_point_counts": {
            "cp_missing_records": int(meta_df["cp_missing_records"].sum()) if not meta_df.empty else 0,
            "cp_non_finite_records": int(meta_df["cp_non_finite_records"].sum()) if not meta_df.empty else 0,
            "cp_ss_lengths_observed": sorted({x for lst in meta_df["cp_lengths_ss"] for x in lst}) if not meta_df.empty else [],
            "cp_ps_lengths_observed": sorted({x for lst in meta_df["cp_lengths_ps"] for x in lst}) if not meta_df.empty else [],
        },
        "variable_ranges": ranges,
        "duplicates_and_anomalies": {
            "duplicate_airfoil_re_ncrit_alpha": dup_op_count,
            "exact_duplicate_polar_rows": exact_dup_count,
            "anomaly_counts": anomaly_counts,
        },
        "parse_errors": parse_errors,
        "sample_airfoil_names": meta_df["airfoil_name"].head(15).tolist() if not meta_df.empty else [],
    }

    with (metrics_dir / "dataset_inspection_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect extracted NASA Airfoil Learning JSON files.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(args.config)
    val_cfg = cfg["validation"]

    summary = summarize_dataset(
        extracted_dir=root / cfg["dataset"]["extracted_dir"],
        interim_dir=root / cfg["dataset"]["interim_dir"],
        metrics_dir=root / cfg["outputs"]["metrics_dir"],
        extreme_cl_abs=val_cfg["extreme_cl_abs"],
        extreme_cd_max=val_cfg["extreme_cd_max"],
        extreme_cm_abs=val_cfg["extreme_cm_abs"],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
