"""Build compact processed geometry and tabular polar stores for Phase 2+.

Reads the raw extracted JSON files once (read-only) and saves:
- data/processed/airfoil_geometries.npz (compact float64 surface coordinates)
- data/processed/polars_core.parquet (core dense Re x Ncrit regime)
- data/processed/polars_ood_flow.parquet (sparse edge Re / Ncrit regime)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_phase2_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load Phase 2 YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase2_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_geometry_npz(extracted_dir: Path, output_npz: Path) -> Dict[str, Any]:
    """Extract all airfoil coordinates into a single compact NPZ archive."""
    json_files = sorted(extracted_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {extracted_dir}")

    stems: List[str] = []
    names: List[str] = []
    n_polars: List[int] = []
    xss_list: List[np.ndarray] = []
    yss_list: List[np.ndarray] = []
    xps_list: List[np.ndarray] = []
    yps_list: List[np.ndarray] = []

    for jf in tqdm(json_files, desc="Packing airfoil geometries", unit="file"):
        with jf.open("r", encoding="utf-8") as f:
            d = json.load(f)
        stems.append(jf.stem)
        names.append(str(d.get("name", jf.stem)))
        n_polars.append(len(d.get("polars", [])))
        xss_list.append(np.asarray(d["xss"], dtype=np.float64))
        yss_list.append(np.asarray(d["yss"], dtype=np.float64))
        xps_list.append(np.asarray(d["xps"], dtype=np.float64))
        yps_list.append(np.asarray(d["yps"], dtype=np.float64))

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        file_stems=np.array(stems, dtype=object),
        airfoil_names=np.array(names, dtype=object),
        n_polars=np.array(n_polars, dtype=np.int32),
        xss=np.vstack(xss_list),
        yss=np.vstack(yss_list),
        xps=np.vstack(xps_list),
        yps=np.vstack(yps_list),
    )

    return {
        "n_airfoils": len(stems),
        "n_active_airfoils": int(sum(1 for c in n_polars if c > 0)),
        "output_npz": str(output_npz),
        "size_bytes": output_npz.stat().st_size,
    }


def build_polar_parquets(
    interim_polar_csv: Path,
    processed_dir: Path,
    core_re_values: List[float],
    core_ncrit_values: List[float],
) -> Dict[str, Any]:
    """Partition Phase 1 summary polar table into compact core & OOD-flow Parquets."""
    if not interim_polar_csv.exists():
        raise FileNotFoundError(f"Missing Phase 1 summary CSV: {interim_polar_csv}")

    df = pd.read_csv(interim_polar_csv)
    keep_cols = [
        "file_stem",
        "airfoil_name",
        "alpha",
        "Re",
        "Ncrit",
        "Cl",
        "Cd",
        "Cdp",
        "Cm",
        "flag_extreme_cd",
    ]
    df = df[keep_cols].copy()

    # Downcast numeric columns cleanly to save RAM and disk
    for col in ("alpha", "Re", "Ncrit", "Cl", "Cd", "Cdp", "Cm"):
        df[col] = df[col].astype(np.float32)

    is_core_re = np.isin(np.round(df["Re"].values, 1), np.round(core_re_values, 1))
    is_core_nc = np.isin(np.round(df["Ncrit"].values, 3), np.round(core_ncrit_values, 3))
    core_mask = is_core_re & is_core_nc

    df_core = df.loc[core_mask].reset_index(drop=True)
    df_ood = df.loc[~core_mask].reset_index(drop=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    core_path = processed_dir / "polars_core.parquet"
    ood_path = processed_dir / "polars_ood_flow.parquet"
    df_core.to_parquet(core_path, index=False)
    df_ood.to_parquet(ood_path, index=False)

    return {
        "core_rows": int(len(df_core)),
        "core_airfoils": int(df_core["file_stem"].nunique()),
        "core_size_bytes": core_path.stat().st_size,
        "ood_rows": int(len(df_ood)),
        "ood_airfoils": int(df_ood["file_stem"].nunique()),
        "ood_size_bytes": ood_path.stat().st_size,
    }


def build_feature_store(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Build compact geometry NPZ and polar Parquet files."""
    root = get_project_root()
    cfg = load_phase2_config(config_path)
    paths = cfg["paths"]
    split_cfg = cfg["splitting"]

    geom_stats = build_geometry_npz(
        extracted_dir=root / paths["extracted_dir"],
        output_npz=root / paths["processed_dir"] / "airfoil_geometries.npz",
    )
    polar_stats = build_polar_parquets(
        interim_polar_csv=root / paths["interim_dir"] / "aerodynamic_polars_summary.csv",
        processed_dir=root / paths["processed_dir"],
        core_re_values=split_cfg["core_re_values"],
        core_ncrit_values=split_cfg["core_ncrit_values"],
    )
    return {"geometry": geom_stats, "polars": polar_stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact Phase 2 geometry and polar stores.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    res = build_feature_store(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
