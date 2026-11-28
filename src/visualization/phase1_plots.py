"""Phase 1 geometry and aerodynamic polar visualizations.

Generates publication-grade exploratory plots from the inspected dataset
without modifying raw files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml


sns.set_theme(style="whitegrid", context="notebook")


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase1_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def select_representative_airfoils(
    geom_df: pd.DataFrame,
    polar_df: pd.DataFrame,
    n_shapes: int = 16,
) -> List[str]:
    """Select diverse representative airfoils spanning thickness and camber quantiles."""
    polar_counts = polar_df.groupby("file_stem").size().rename("polar_count")
    merged = geom_df.merge(polar_counts, on="file_stem", how="left").fillna({"polar_count": 0})
    eligible = merged[(~merged["is_malformed"]) & (merged["polar_count"] > 0)].copy()
    if eligible.empty:
        eligible = merged.copy()

    # Stratify by thickness and camber to guarantee diverse shapes
    eligible["t_bin"] = pd.qcut(eligible["max_thickness_c"], q=4, labels=False, duplicates="drop")
    eligible["c_bin"] = pd.qcut(eligible["max_camber_c"], q=4, labels=False, duplicates="drop")

    selected: List[str] = []
    for _, grp in eligible.groupby(["t_bin", "c_bin"]):
        # Prefer airfoils with rich polar coverage
        best = grp.sort_values(["polar_count", "airfoil_name"], ascending=[False, True]).iloc[0]
        selected.append(str(best["file_stem"]))

    if len(selected) < n_shapes:
        remaining = eligible[~eligible["file_stem"].isin(selected)].sort_values(
            ["polar_count", "max_thickness_c"], ascending=[False, True]
        )
        for stem in remaining["file_stem"].tolist():
            selected.append(str(stem))
            if len(selected) >= n_shapes:
                break

    return selected[:n_shapes]


def plot_representative_airfoils(
    extracted_dir: Path,
    geom_df: pd.DataFrame,
    polar_df: pd.DataFrame,
    output_path: Path,
    n_shapes: int = 16,
) -> List[str]:
    """Plot a grid of at least 12 representative airfoil geometries."""
    stems = select_representative_airfoils(geom_df, polar_df, n_shapes=max(12, n_shapes))
    ncols = 4
    nrows = int(np.ceil(len(stems) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    stem_to_meta = geom_df.set_index("file_stem").to_dict(orient="index")

    for ax, stem in zip(axes_flat, stems):
        json_matches = list(extracted_dir.rglob(f"{stem}.json"))
        if not json_matches:
            ax.set_visible(False)
            continue
        with json_matches[0].open("r", encoding="utf-8") as f:
            data = json.load(f)

        xss = np.asarray(data["xss"], dtype=float)
        yss = np.asarray(data["yss"], dtype=float)
        xps = np.asarray(data["xps"], dtype=float)
        yps = np.asarray(data["yps"], dtype=float)

        ax.plot(xss, yss, color="#1f77b4", lw=1.8, label="Upper (suction)")
        ax.plot(xps, yps, color="#d62728", lw=1.8, label="Lower (pressure)")
        ax.fill_between(xss, np.interp(xss, xps, yps), yss, color="#1f77b4", alpha=0.10)
        ax.axhline(0.0, color="gray", lw=0.6, ls="--")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.22, 0.28)

        meta = stem_to_meta.get(stem, {})
        t_pct = meta.get("max_thickness_c", 0.0) * 100.0
        c_pct = meta.get("max_camber_c", 0.0) * 100.0
        short_name = str(data.get("name", stem))[:28]
        ax.set_title(f"{short_name}\n(t/c={t_pct:.1f}%, camber={c_pct:.1f}%)", fontsize=9)
        ax.set_xlabel("x/c", fontsize=8)
        ax.set_ylabel("y/c", fontsize=8)
        ax.tick_params(labelsize=7)

    for ax in axes_flat[len(stems):]:
        ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Representative Airfoil Geometries from NASA Airfoil Learning Dataset", fontsize=13, y=1.05)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return stems


def plot_geometry_distributions(geom_df: pd.DataFrame, output_path: Path) -> None:
    """Plot distributions of geometric descriptors and TE gap across all airfoils."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    sns.histplot(geom_df["max_thickness_c"] * 100.0, bins=35, kde=True, ax=axes[0, 0], color="#1f77b4")
    axes[0, 0].set_title("Maximum Thickness Ratio Distribution")
    axes[0, 0].set_xlabel("Max Thickness (% chord)")

    sns.histplot(geom_df["max_camber_c"] * 100.0, bins=35, kde=True, ax=axes[0, 1], color="#2ca02c")
    axes[0, 1].set_title("Maximum Camber Ratio Distribution")
    axes[0, 1].set_xlabel("Max Camber (% chord)")

    sc = axes[1, 0].scatter(
        geom_df["x_max_thickness_c"],
        geom_df["max_thickness_c"] * 100.0,
        c=geom_df["max_camber_c"] * 100.0,
        cmap="coolwarm",
        alpha=0.75,
        s=22,
        edgecolors="none",
    )
    fig.colorbar(sc, ax=axes[1, 0], label="Max Camber (% chord)")
    axes[1, 0].set_title("Thickness Location vs. Max Thickness")
    axes[1, 0].set_xlabel("x / c at Max Thickness")
    axes[1, 0].set_ylabel("Max Thickness (% chord)")

    sns.histplot(geom_df["te_gap"] * 100.0, bins=35, ax=axes[1, 1], color="#9467bd")
    axes[1, 1].set_title("Trailing-Edge Gap Distribution")
    axes[1, 1].set_xlabel("TE Gap (% chord)")

    fig.suptitle("Airfoil Geometric Descriptor Distributions", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _pick_multi_re_airfoils(polar_df: pd.DataFrame, ncrit_ref: float = 9.0, n_airfoils: int = 4) -> List[str]:
    """Select airfoils with rich Reynolds number coverage at ncrit_ref."""
    sub = polar_df[np.isclose(polar_df["Ncrit"], ncrit_ref)]
    cov = (
        sub.groupby("file_stem")
        .agg(n_re=("Re", "nunique"), n_rows=("alpha", "size"))
        .sort_values(["n_re", "n_rows"], ascending=False)
    )
    return cov.head(n_airfoils).index.tolist()


def _pick_multi_ncrit_airfoils(polar_df: pd.DataFrame, re_ref: float = 200000.0, n_airfoils: int = 4) -> List[str]:
    """Select airfoils with multiple Ncrit values at re_ref."""
    sub = polar_df[np.isclose(polar_df["Re"], re_ref)]
    cov = (
        sub.groupby("file_stem")
        .agg(n_ncrit=("Ncrit", "nunique"), n_rows=("alpha", "size"))
        .sort_values(["n_ncrit", "n_rows"], ascending=False)
    )
    return cov[cov["n_ncrit"] > 1].head(n_airfoils).index.tolist()


def _plot_polar_grid(
    df_sub: pd.DataFrame,
    stems: List[str],
    group_col: str,
    label_fmt: str,
    palette_name: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot 5-column aerodynamic polar grid (CL, CD, Cm, Drag Polar, L/D) for chosen stems."""
    fig, axes = plt.subplots(len(stems), 5, figsize=(21, 3.8 * len(stems)), constrained_layout=True)
    if len(stems) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, stem in enumerate(stems):
        af_df = df_sub[df_sub["file_stem"] == stem]
        af_name = str(af_df["airfoil_name"].iloc[0])[:26] if not af_df.empty else stem
        vals = sorted(af_df[group_col].unique())
        palette = sns.color_palette(palette_name, max(1, len(vals)))

        for c_val, v in zip(palette, vals):
            grp = af_df[af_df[group_col] == v].sort_values("alpha")
            lbl = label_fmt.format(v)
            axes[r_idx, 0].plot(grp["alpha"], grp["Cl"], marker="o", ms=2.5, lw=1.4, color=c_val, label=lbl)
            axes[r_idx, 1].plot(grp["alpha"], grp["Cd"], marker="o", ms=2.5, lw=1.4, color=c_val)
            axes[r_idx, 2].plot(grp["alpha"], grp["Cm"], marker="o", ms=2.5, lw=1.4, color=c_val)
            axes[r_idx, 3].plot(grp["Cd"], grp["Cl"], marker="o", ms=2.5, lw=1.4, color=c_val)
            axes[r_idx, 4].plot(grp["alpha"], grp["CL_CD"], marker="o", ms=2.5, lw=1.4, color=c_val)

        axes[r_idx, 0].set_ylabel(f"{af_name}\nCL", fontsize=9)
        axes[r_idx, 1].set_ylabel("CD", fontsize=9)
        axes[r_idx, 2].set_ylabel("Cm", fontsize=9)
        axes[r_idx, 3].set_ylabel("CL", fontsize=9)
        axes[r_idx, 4].set_ylabel("CL / CD", fontsize=9)
        for c_idx, xlabel in enumerate(["alpha (deg)", "alpha (deg)", "alpha (deg)", "CD", "alpha (deg)"]):
            axes[r_idx, c_idx].set_xlabel(xlabel, fontsize=8)
            axes[r_idx, c_idx].tick_params(labelsize=8)
        axes[r_idx, 0].legend(fontsize=7, loc="best")

    for c_idx, col_title in enumerate(["CL vs alpha", "CD vs alpha", "Cm vs alpha", "Drag Polar (CL vs CD)", "L/D vs alpha"]):
        axes[0, c_idx].set_title(col_title, fontsize=10)

    fig.suptitle(title, fontsize=13, y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_aerodynamic_polars_by_condition(
    polar_df: pd.DataFrame,
    output_re_path: Path,
    output_ncrit_path: Path,
    n_airfoils: int = 4,
) -> Dict[str, List[str]]:
    """Plot CL, CD, Cm, drag polar, and CL/CD across Re and Ncrit separately."""
    df_work = polar_df.copy()
    df_work["CL_CD"] = np.where(df_work["Cd"] > 1e-6, df_work["Cl"] / df_work["Cd"], np.nan)

    ncrit_ref = 9.0
    re_stems = _pick_multi_re_airfoils(df_work, ncrit_ref=ncrit_ref, n_airfoils=n_airfoils)
    df_re = df_work[(df_work["file_stem"].isin(re_stems)) & np.isclose(df_work["Ncrit"], ncrit_ref)]
    _plot_polar_grid(
        df_sub=df_re,
        stems=re_stems,
        group_col="Re",
        label_fmt="Re={:.0e}",
        palette_name="viridis",
        title=f"Influence of Reynolds Number on Aerodynamic Polars (Ncrit = {ncrit_ref:g})",
        output_path=output_re_path,
    )

    re_ref = 200000.0
    ncrit_stems = _pick_multi_ncrit_airfoils(df_work, re_ref=re_ref, n_airfoils=n_airfoils)
    df_nc = df_work[(df_work["file_stem"].isin(ncrit_stems)) & np.isclose(df_work["Re"], re_ref)]
    _plot_polar_grid(
        df_sub=df_nc,
        stems=ncrit_stems,
        group_col="Ncrit",
        label_fmt="Ncrit={:g}",
        palette_name="plasma",
        title=f"Influence of Ncrit on Aerodynamic Polars (Re = {re_ref:.0e})",
        output_path=output_ncrit_path,
    )

    return {"re_stems": re_stems, "ncrit_stems": ncrit_stems}


def plot_anomalous_cases(
    extracted_dir: Path,
    polar_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot flagged geometry anomalies, extreme shapes, and XFOIL solver spikes."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    # 1. Malformed surface-crossing airfoil (ua79sfm-il)
    ua_path = list(extracted_dir.rglob("ua79sfm-il*.json"))
    if ua_path:
        with ua_path[0].open("r", encoding="utf-8") as f:
            d = json.load(f)
        axes[0, 0].plot(d["xss"], d["yss"], label="Upper (xss, yss)", color="#1f77b4", lw=1.8)
        axes[0, 0].plot(d["xps"], d["yps"], label="Lower (xps, yps)", color="#d62728", lw=1.8)
        axes[0, 0].set_aspect("equal", adjustable="box")
        axes[0, 0].set_title("Malformed / Crossed Geometry: ua79sfm-il (0 polars)")
        axes[0, 0].set_xlabel("x/c")
        axes[0, 0].set_ylabel("y/c")
        axes[0, 0].legend(fontsize=8)

    # 2. Extreme thick / blunt-TE airfoils (fx79w660a-il and ah93w480b-il)
    for stem, color, lbl in [
        ("fx79w660a-il", "#2ca02c", "fx79w660a-il (t/c=66.4%)"),
        ("ah93w480b-il", "#9467bd", "ah93w480b-il (t/c=47.8%, TE gap=23.4%)"),
    ]:
        matches = list(extracted_dir.rglob(f"{stem}*.json"))
        if matches:
            with matches[0].open("r", encoding="utf-8") as f:
                d = json.load(f)
            axes[0, 1].plot(d["xss"], d["yss"], color=color, lw=1.8, label=lbl)
            axes[0, 1].plot(d["xps"], d["yps"], color=color, lw=1.8, ls="--")
    axes[0, 1].set_aspect("equal", adjustable="box")
    axes[0, 1].set_title("Extreme Thick & Blunt-TE Geometries")
    axes[0, 1].set_xlabel("x/c")
    axes[0, 1].set_ylabel("y/c")
    axes[0, 1].legend(fontsize=8)

    # 3. XFOIL CD spike in e332-il (Re=1e6, Ncrit=9)
    e332 = polar_df[
        polar_df["file_stem"].str.startswith("e332-il")
        & np.isclose(polar_df["Re"], 1e6)
        & np.isclose(polar_df["Ncrit"], 9.0)
    ].sort_values("alpha")
    if not e332.empty:
        axes[1, 0].plot(e332["alpha"], e332["Cd"], marker="o", ms=3.5, lw=1.5, color="#d62728")
        axes[1, 0].set_title("XFOIL Single-Point CD Spike: e332-il (Re=1e6, Ncrit=9)")
        axes[1, 0].set_xlabel("alpha (deg)")
        axes[1, 0].set_ylabel("CD")

    # 4. Extreme CD outlier in goe10k-il (Re=1e6, Ncrit=9)
    goe10k = polar_df[
        polar_df["file_stem"].str.startswith("goe10k-il")
        & np.isclose(polar_df["Re"], 1e6)
        & np.isclose(polar_df["Ncrit"], 9.0)
    ].sort_values("alpha")
    if not goe10k.empty:
        axes[1, 1].plot(goe10k["alpha"], goe10k["Cd"], marker="o", ms=3.5, lw=1.5, color="#ff7f0e")
        axes[1, 1].set_title("XFOIL Extreme CD Outlier: goe10k-il (Re=1e6, Ncrit=9)")
        axes[1, 1].set_xlabel("alpha (deg)")
        axes[1, 1].set_ylabel("CD")

    fig.suptitle("Data Quality Diagnostics: Malformed Shapes, Extreme Geometries & XFOIL Anomalies", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_aerodynamic_overview(polar_df: pd.DataFrame, output_path: Path) -> None:
    """Plot global distributions of flow conditions, target coefficients, and anomalies."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    # 1. Re x Ncrit sample counts heatmap
    pivot = polar_df.pivot_table(index="Ncrit", columns="Re", values="alpha", aggfunc="count", fill_value=0)
    sns.heatmap(pivot, annot=True, fmt="d", cmap="Blues", ax=axes[0, 0], cbar=False)
    axes[0, 0].set_title("Record Count by (Re, Ncrit)")
    axes[0, 0].set_xlabel("Reynolds Number")
    axes[0, 0].set_ylabel("Ncrit")

    # 2. Alpha distribution
    sns.histplot(polar_df["alpha"].dropna(), bins=45, ax=axes[0, 1], color="#1f77b4")
    axes[0, 1].set_title("Angle of Attack (alpha) Distribution")
    axes[0, 1].set_xlabel("alpha (deg)")

    # 3. CL distribution
    sns.histplot(polar_df["Cl"].dropna(), bins=50, ax=axes[0, 2], color="#2ca02c")
    axes[0, 2].set_title("Lift Coefficient (CL) Distribution")
    axes[0, 2].set_xlabel("CL")

    # 4. CD distribution (log10)
    valid_cd = polar_df.loc[polar_df["Cd"] > 0, "Cd"].dropna()
    sns.histplot(np.log10(valid_cd), bins=50, ax=axes[1, 0], color="#d62728")
    axes[1, 0].set_title("Log10 Drag Coefficient Distribution (CD > 0)")
    axes[1, 0].set_xlabel("log10(CD)")

    # 5. Cm distribution
    sns.histplot(polar_df["Cm"].dropna(), bins=50, ax=axes[1, 1], color="#9467bd")
    axes[1, 1].set_title("Pitching Moment Coefficient (Cm) Distribution")
    axes[1, 1].set_xlabel("Cm")

    # 6. Global Drag Polar scatter (subsampled if huge) highlighting flagged points
    flagged = (
        polar_df["flag_non_positive_cd"]
        | polar_df["flag_extreme_cl"]
        | polar_df["flag_extreme_cd"]
        | polar_df["flag_extreme_cm"]
        | polar_df["flag_cdp_gt_cd"]
    )
    normal_df = polar_df[~flagged]
    if len(normal_df) > 40000:
        normal_df = normal_df.sample(40000, random_state=42)
    axes[1, 2].scatter(normal_df["Cd"], normal_df["Cl"], s=3, alpha=0.18, color="#1f77b4", label="Nominal")
    anom_df = polar_df[flagged]
    if not anom_df.empty:
        axes[1, 2].scatter(anom_df["Cd"], anom_df["Cl"], s=14, alpha=0.8, color="#d62728", label=f"Flagged ({len(anom_df)})")
    axes[1, 2].set_title("Global CL vs CD (Nominal vs. Flagged)")
    axes[1, 2].set_xlabel("CD")
    axes[1, 2].set_ylabel("CL")
    axes[1, 2].legend(fontsize=8)

    fig.suptitle("NASA Airfoil Learning Dataset: Flow Conditions & Aerodynamic Targets Overview", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_phase1_plots(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate all Phase 1 geometry and aerodynamic figures."""
    root = get_project_root()
    cfg = load_config(config_path)
    interim_dir = root / cfg["dataset"]["interim_dir"]
    figures_dir = root / cfg["outputs"]["figures_dir"]
    extracted_dir = root / cfg["dataset"]["extracted_dir"]

    geom_df = pd.read_csv(interim_dir / "geometry_validation.csv")
    polar_df = pd.read_csv(interim_dir / "aerodynamic_polars_summary.csv")

    rep_stems = plot_representative_airfoils(
        extracted_dir=extracted_dir,
        geom_df=geom_df,
        polar_df=polar_df,
        output_path=figures_dir / "representative_airfoils_grid.png",
        n_shapes=cfg["outputs"]["n_representative_airfoils"],
    )
    plot_geometry_distributions(
        geom_df=geom_df,
        output_path=figures_dir / "geometry_descriptor_distributions.png",
    )
    polar_stems = plot_aerodynamic_polars_by_condition(
        polar_df=polar_df,
        output_re_path=figures_dir / "aerodynamic_polars_by_re.png",
        output_ncrit_path=figures_dir / "aerodynamic_polars_by_ncrit.png",
        n_airfoils=4,
    )
    plot_dataset_aerodynamic_overview(
        polar_df=polar_df,
        output_path=figures_dir / "dataset_aerodynamic_overview.png",
    )
    plot_anomalous_cases(
        extracted_dir=extracted_dir,
        polar_df=polar_df,
        output_path=figures_dir / "anomalous_cases_diagnostics.png",
    )

    return {
        "representative_airfoil_stems": rep_stems,
        "polar_airfoil_stems": polar_stems,
        "figures": [
            "reports/figures/representative_airfoils_grid.png",
            "reports/figures/geometry_descriptor_distributions.png",
            "reports/figures/aerodynamic_polars_by_re.png",
            "reports/figures/aerodynamic_polars_by_ncrit.png",
            "reports/figures/dataset_aerodynamic_overview.png",
            "reports/figures/anomalous_cases_diagnostics.png",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 1 geometry and aerodynamic plots.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    args = parser.parse_args()
    result = generate_all_phase1_plots(args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
