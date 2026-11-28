"""Leak-free grouped airfoil splitting with near-duplicate clustering.

Clusters exact and near-duplicate airfoil geometries into connected components
so related shapes always reside in the same data partition, then performs
a deterministic stratified grouped split into train / val / test.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_phase2_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load Phase 2 YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase2_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_geometry_clusters(
    file_stems: List[str],
    geometry_vectors: np.ndarray,
    rms_threshold: float = 1e-3,
) -> Tuple[np.ndarray, List[List[str]]]:
    """Group airfoils into connected components when RMS y-difference < rms_threshold."""
    n, dim = geometry_vectors.shape
    norms_sq = np.sum(geometry_vectors**2, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, norms_sq + norms_sq.T - 2.0 * (geometry_vectors @ geometry_vectors.T))
    rms_dist = np.sqrt(dist_sq / float(dim))

    adj: Dict[int, List[int]] = defaultdict(list)
    upper_i, upper_j = np.where(np.triu(rms_dist < rms_threshold, k=1))
    for i, j in zip(upper_i.tolist(), upper_j.tolist()):
        adj[i].append(j)
        adj[j].append(i)

    cluster_ids = np.full(n, -1, dtype=np.int32)
    multi_clusters: List[List[str]] = []
    cid = 0
    for start in range(n):
        if cluster_ids[start] != -1:
            continue
        queue = deque([start])
        cluster_ids[start] = cid
        members = [start]
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if cluster_ids[v] == -1:
                    cluster_ids[v] = cid
                    queue.append(v)
                    members.append(v)
        if len(members) > 1:
            multi_clusters.append([file_stems[m] for m in members])
        cid += 1

    return cluster_ids, multi_clusters


def assign_stratified_cluster_splits(
    cluster_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each geometry cluster deterministically to train, val, or test."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Split fractions must sum to 1.0")

    rng = np.random.default_rng(seed)
    df = cluster_df.copy()

    # Stratify clusters by thickness & camber quantiles
    t_bins = pd.qcut(df["mean_thickness_c"], q=4, labels=False, duplicates="drop")
    c_bins = pd.qcut(df["mean_camber_c"], q=4, labels=False, duplicates="drop")
    df["stratum"] = t_bins.astype(str) + "_" + c_bins.astype(str)

    cluster_to_split: Dict[int, str] = {}
    for _, grp in df.groupby("stratum", sort=True):
        cids = grp["cluster_id"].to_numpy().copy()
        rng.shuffle(cids)
        m = len(cids)
        n_test = max(1, int(round(m * test_frac))) if m >= 5 else (1 if m >= 3 else 0)
        n_val = max(1, int(round(m * val_frac))) if m >= 4 else (1 if m == 2 else 0)
        # Ensure train gets the majority
        if n_test + n_val >= m:
            n_test = min(n_test, max(0, m - 2))
            n_val = min(n_val, max(0, m - 1 - n_test))

        for k, cid in enumerate(cids):
            if k < n_test:
                cluster_to_split[int(cid)] = "test"
            elif k < n_test + n_val:
                cluster_to_split[int(cid)] = "val"
            else:
                cluster_to_split[int(cid)] = "train"

    df["split"] = df["cluster_id"].map(cluster_to_split)
    return df


def create_grouped_splits(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Create and validate leak-free airfoil cluster splits for Phase 2+."""
    root = get_project_root()
    cfg = load_phase2_config(config_path)
    paths = cfg["paths"]
    split_cfg = cfg["splitting"]

    processed_dir = root / paths["processed_dir"]
    interim_dir = root / paths["interim_dir"]
    metrics_dir = root / paths["metrics_dir"]

    geom_npz = np.load(processed_dir / "airfoil_geometries.npz", allow_pickle=True)
    geom_val_df = pd.read_csv(interim_dir / "geometry_validation.csv")
    polars_core = pd.read_parquet(processed_dir / "polars_core.parquet", columns=["file_stem"])
    polars_ood = pd.read_parquet(processed_dir / "polars_ood_flow.parquet", columns=["file_stem"])

    core_counts = polars_core["file_stem"].value_counts().to_dict()
    ood_counts = polars_ood["file_stem"].value_counts().to_dict()

    all_stems = [str(s) for s in geom_npz["file_stems"]]
    all_names = [str(s) for s in geom_npz["airfoil_names"]]
    all_n_polars = geom_npz["n_polars"]
    xss = geom_npz["xss"]
    yss = geom_npz["yss"]
    xps = geom_npz["xps"]
    yps = geom_npz["yps"]

    malformed_set = set(geom_val_df.loc[geom_val_df["is_malformed"], "file_stem"].astype(str))
    common_x = np.linspace(0.0, 1.0, 100)

    active_indices: List[int] = []
    active_stems: List[str] = []
    active_vecs: List[np.ndarray] = []

    for idx, (stem, n_p) in enumerate(zip(all_stems, all_n_polars)):
        if int(n_p) > 0 and stem not in malformed_set:
            active_indices.append(idx)
            active_stems.append(stem)
            yss_u = np.interp(common_x, xss[idx], yss[idx])
            yps_u = np.interp(common_x, xps[idx], yps[idx])
            active_vecs.append(np.concatenate([yss_u, yps_u]))

    vec_matrix = np.vstack(active_vecs)
    cluster_ids, multi_clusters = compute_geometry_clusters(
        active_stems,
        vec_matrix,
        rms_threshold=split_cfg["near_dup_rms_threshold"],
    )

    stem_to_geom = geom_val_df.set_index("file_stem").to_dict(orient="index")
    af_df = pd.DataFrame(
        {
            "file_stem": active_stems,
            "airfoil_name": [all_names[i] for i in active_indices],
            "cluster_id": cluster_ids,
            "max_thickness_c": [stem_to_geom[s]["max_thickness_c"] for s in active_stems],
            "max_camber_c": [stem_to_geom[s]["max_camber_c"] for s in active_stems],
            "te_gap": [stem_to_geom[s]["te_gap"] for s in active_stems],
            "n_polars_core": [int(core_counts.get(s, 0)) for s in active_stems],
            "n_polars_ood": [int(ood_counts.get(s, 0)) for s in active_stems],
        }
    )

    cluster_summary = (
        af_df.groupby("cluster_id", as_index=False)
        .agg(
            mean_thickness_c=("max_thickness_c", "mean"),
            mean_camber_c=("max_camber_c", "mean"),
            n_airfoils=("file_stem", "size"),
        )
    )

    assigned_clusters = assign_stratified_cluster_splits(
        cluster_summary,
        train_frac=split_cfg["train_frac"],
        val_frac=split_cfg["val_frac"],
        test_frac=split_cfg["test_frac"],
        seed=cfg["project"]["random_seed"],
    )

    af_df = af_df.merge(assigned_clusters[["cluster_id", "split"]], on="cluster_id", how="left")

    # Strict leakage assertions
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        stems_a = set(af_df.loc[af_df["split"] == a, "file_stem"])
        stems_b = set(af_df.loc[af_df["split"] == b, "file_stem"])
        cids_a = set(af_df.loc[af_df["split"] == a, "cluster_id"])
        cids_b = set(af_df.loc[af_df["split"] == b, "cluster_id"])
        assert stems_a.isdisjoint(stems_b), f"Airfoil overlap between {a} and {b}"
        assert cids_a.isdisjoint(cids_b), f"Near-duplicate cluster overlap between {a} and {b}"

    splits_path = processed_dir / "airfoil_splits.csv"
    af_df.to_csv(splits_path, index=False)

    summary = {
        "n_active_airfoils": int(len(af_df)),
        "n_clusters": int(af_df["cluster_id"].nunique()),
        "multi_airfoil_clusters": multi_clusters,
        "split_counts": {
            sp: {
                "airfoils": int((af_df["split"] == sp).sum()),
                "clusters": int(af_df.loc[af_df["split"] == sp, "cluster_id"].nunique()),
                "core_rows": int(af_df.loc[af_df["split"] == sp, "n_polars_core"].sum()),
                "ood_rows": int(af_df.loc[af_df["split"] == sp, "n_polars_ood"].sum()),
                "thickness_mean": float(af_df.loc[af_df["split"] == sp, "max_thickness_c"].mean()),
                "camber_mean": float(af_df.loc[af_df["split"] == sp, "max_camber_c"].mean()),
            }
            for sp in ("train", "val", "test")
        },
        "zero_leakage_verified": True,
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leak-free clustered airfoil splits.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    summary = create_grouped_splits(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
