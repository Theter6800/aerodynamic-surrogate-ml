"""Phase 2 diagnostic visualizations: CST fidelity, split balance,
representation ablations, parity plots, and unseen-airfoil polar curves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.features.build_features import get_project_root, load_phase2_config
from src.geometry.parameterize import fit_cst_airfoil, reconstruct_cst_surface


sns.set_theme(style="whitegrid", context="notebook")


def plot_cst_reconstruction(
    geom_npz_path: Path,
    airfoil_features_df: pd.DataFrame,
    output_path: Path,
    cst_order: int = 7,
) -> None:
    """Plot CST shape reconstruction on 5 diverse airfoils plus global RMSE histogram."""
    npz = np.load(geom_npz_path, allow_pickle=True)
    stem_to_idx = {str(s): i for i, s in enumerate(npz["file_stems"])}

    df_sorted = airfoil_features_df.sort_values("max_thickness_c")
    pick_indices = np.linspace(0, len(df_sorted) - 1, 5, dtype=int)
    chosen_stems = df_sorted.iloc[pick_indices]["file_stem"].tolist()

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    axes_flat = axes.ravel()

    for ax, stem in zip(axes_flat[:5], chosen_stems):
        idx = stem_to_idx[str(stem)]
        xss, yss = npz["xss"][idx], npz["yss"][idx]
        xps, yps = npz["xps"][idx], npz["yps"][idx]
        fit = fit_cst_airfoil(xss, yss, xps, yps, order=cst_order)
        yss_hat = reconstruct_cst_surface(xss, fit["w_upper"], fit["y_te_upper"])
        yps_hat = reconstruct_cst_surface(xps, fit["w_lower"], fit["y_te_lower"])

        ax.plot(xss, yss, color="#1f77b4", lw=2.0, label="True")
        ax.plot(xps, yps, color="#1f77b4", lw=2.0)
        ax.plot(xss, yss_hat, color="#d62728", lw=1.4, ls="--", label=f"CST (order={cst_order})")
        ax.plot(xps, yps_hat, color="#d62728", lw=1.4, ls="--")
        ax.set_aspect("equal", adjustable="box")
        short_name = str(stem)[:26]
        ax.set_title(f"{short_name}\nRMSE = {fit['reconstruction_rmse']:.2e}", fontsize=9)
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.legend(fontsize=7)

    # Panel 6: Distribution of log10 CST reconstruction RMSE across all 818 airfoils
    rmses = airfoil_features_df["cst_recon_rmse"].to_numpy()
    sns.histplot(np.log10(np.clip(rmses, 1e-12, None)), bins=35, ax=axes_flat[5], color="#2ca02c")
    axes_flat[5].axvline(np.log10(np.median(rmses)), color="black", ls="--", lw=1.5, label=f"Median={np.median(rmses):.2e}")
    axes_flat[5].set_title(f"CST Order-{cst_order} Reconstruction RMSE (818 Airfoils)")
    axes_flat[5].set_xlabel("log10(RMSE in y/c)")
    axes_flat[5].legend(fontsize=8)

    fig.suptitle(f"Kulfan CST Parameterization Fidelity (Order {cst_order})", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_split_distributions(splits_df: pd.DataFrame, output_path: Path) -> None:
    """Visualize thickness, camber, and sample balance across train / val / test clusters."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    for sp, col in (("train", "#1f77b4"), ("val", "#2ca02c"), ("test", "#ff7f0e")):
        sub = splits_df[splits_df["split"] == sp]
        sns.kdeplot(sub["max_thickness_c"] * 100.0, ax=axes[0], label=f"{sp} (n={len(sub)})", color=col, lw=2)
        sns.kdeplot(sub["max_camber_c"] * 100.0, ax=axes[1], label=f"{sp}", color=col, lw=2)

    axes[0].set_title("Max Thickness Balance Across Splits")
    axes[0].set_xlabel("Max Thickness (% chord)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Max Camber Balance Across Splits")
    axes[1].set_xlabel("Max Camber (% chord)")
    axes[1].legend(fontsize=8)

    counts = splits_df.groupby("split", as_index=False)["n_polars_core"].sum()
    sns.barplot(
        data=counts,
        x="split",
        y="n_polars_core",
        hue="split",
        order=["train", "val", "test"],
        hue_order=["train", "val", "test"],
        palette=["#1f77b4", "#2ca02c", "#ff7f0e"],
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Core Polar Records per Split")
    axes[2].set_xlabel("Split")
    axes[2].set_ylabel("Row Count")

    fig.suptitle("Leak-Free Clustered Split Integrity & Stratification", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_validation_comparison(results_json_path: Path, output_path: Path) -> None:
    """Plot representation ablation and model comparison on the validation set."""
    with results_json_path.open("r", encoding="utf-8") as f:
        res = json.load(f)

    rows = []
    for exp in res["experiments"]:
        label = f"{exp['model']} | {exp['representation']} ({exp['cd_transform']})"
        vm = exp["val_metrics"]
        rows.append(
            {
                "label": label,
                "cl_rmse": vm["Cl"]["rmse"],
                "cd_counts_mae": vm["Cd"]["drag_counts_mae"],
                "cm_rmse": vm["Cm"]["rmse"],
                "cd_r2": vm["Cd"]["r2"],
            }
        )
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    y_pos = np.arange(len(df))

    axes[0].barh(y_pos, df["cl_rmse"], color="#1f77b4")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df["label"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Validation RMSE (Cl)")
    axes[0].set_title("Lift Coefficient Error (Lower = Better)")

    axes[1].barh(y_pos, df["cd_counts_mae"], color="#d62728")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Validation MAE (Drag Counts, 1e-4 Cd)")
    axes[1].set_title("Drag Error in Counts (Lower = Better)")

    axes[2].barh(y_pos, df["cm_rmse"], color="#9467bd")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Validation RMSE (Cm)")
    axes[2].set_title("Pitching Moment Error (Lower = Better)")

    fig.suptitle("Phase 2 Unseen-Airfoil Validation Comparison (Models & Representations)", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_validation_parity(val_pred_df: pd.DataFrame, output_path: Path) -> None:
    """Plot predicted vs true hexbin parity for Cl, Cd, and Cm on unseen validation airfoils."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    specs = [
        ("Cl", "Cl_pred", "Lift Coefficient (CL)"),
        ("Cd", "Cd_pred", "Drag Coefficient (CD)"),
        ("Cm", "Cm_pred", "Pitching Moment (Cm)"),
    ]
    for ax, (t_col, p_col, title) in zip(axes, specs):
        yt = val_pred_df[t_col].to_numpy()
        yp = val_pred_df[p_col].to_numpy()
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        hb = ax.hexbin(yt, yp, gridsize=65, bins="log", cmap="viridis", mincnt=1)
        ax.plot([lo, hi], [lo, hi], color="red", lw=1.4, ls="--", label="y = x")
        ax.set_xlabel(f"XFOIL True {t_col}")
        ax.set_ylabel(f"Predicted {t_col}")
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.colorbar(hb, ax=ax, label="log10(count)")

    fig.suptitle("Validation Parity Plots on Unseen Airfoils (Best Phase 2 Baseline)", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_unseen_polar_reconstructions(
    val_pred_df: pd.DataFrame,
    output_path: Path,
    model_label: str = "Best Phase 2 Baseline",
) -> None:
    """Compare true vs predicted aerodynamic curves on 4 unseen validation airfoils."""
    # Pick 4 airfoils with rich Re coverage at Ncrit=9
    sub = val_pred_df[np.isclose(val_pred_df["Ncrit"], 9.0)]
    cov = sub.groupby("file_stem")["Re"].agg(["nunique", "size"]).sort_values(["nunique", "size"], ascending=False)
    stems = cov.head(4).index.tolist()

    fig, axes = plt.subplots(len(stems), 4, figsize=(18, 3.6 * len(stems)), constrained_layout=True)
    if len(stems) == 1:
        axes = np.expand_dims(axes, axis=0)

    re_to_plot = [100000.0, 500000.0, 1000000.0]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    for r_idx, stem in enumerate(stems):
        af_df = sub[sub["file_stem"] == stem]
        af_name = str(af_df["airfoil_name"].iloc[0])[:26]
        for re_v, col in zip(re_to_plot, colors):
            grp = af_df[np.isclose(af_df["Re"], re_v)].sort_values("alpha")
            if grp.empty:
                continue
            lbl_true = f"XFOIL Re={re_v:.0e}"
            lbl_pred = f"Pred Re={re_v:.0e}"
            axes[r_idx, 0].plot(grp["alpha"], grp["Cl"], color=col, lw=1.8, label=lbl_true)
            axes[r_idx, 0].plot(grp["alpha"], grp["Cl_pred"], color=col, lw=1.5, ls="--", label=lbl_pred)
            axes[r_idx, 1].plot(grp["alpha"], grp["Cd"], color=col, lw=1.8)
            axes[r_idx, 1].plot(grp["alpha"], grp["Cd_pred"], color=col, lw=1.5, ls="--")
            axes[r_idx, 2].plot(grp["alpha"], grp["Cm"], color=col, lw=1.8)
            axes[r_idx, 2].plot(grp["alpha"], grp["Cm_pred"], color=col, lw=1.5, ls="--")
            axes[r_idx, 3].plot(grp["Cd"], grp["Cl"], color=col, lw=1.8)
            axes[r_idx, 3].plot(grp["Cd_pred"], grp["Cl_pred"], color=col, lw=1.5, ls="--")

        axes[r_idx, 0].set_ylabel(f"{af_name}\nCL")
        axes[r_idx, 1].set_ylabel("CD")
        axes[r_idx, 2].set_ylabel("Cm")
        axes[r_idx, 3].set_ylabel("CL")
        for c_idx, xl in enumerate(["alpha (deg)", "alpha (deg)", "alpha (deg)", "CD"]):
            axes[r_idx, c_idx].set_xlabel(xl, fontsize=8)
            axes[r_idx, c_idx].tick_params(labelsize=8)
        axes[r_idx, 0].legend(fontsize=6.5, ncol=2)

    for c_idx, ttl in enumerate(["CL vs alpha", "CD vs alpha", "Cm vs alpha", "Drag Polar (CL vs CD)"]):
        axes[0, c_idx].set_title(ttl, fontsize=10)

    fig.suptitle(f"Unseen Validation Airfoils: True XFOIL (solid) vs. {model_label} (dashed), Ncrit=9", fontsize=13, y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_phase2_plots(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate all Phase 2 diagnostic and validation plots."""
    root = get_project_root()
    cfg = load_phase2_config(config_path)
    paths = cfg["paths"]
    processed_dir = root / paths["processed_dir"]
    metrics_dir = root / paths["metrics_dir"]
    figures_dir = root / paths["figures_dir"]

    af_features = pd.read_parquet(processed_dir / "airfoil_features.parquet")
    splits_df = pd.read_csv(processed_dir / "airfoil_splits.csv")
    val_pred_df = pd.read_parquet(processed_dir / "val_predictions_best_baseline.parquet")

    plot_cst_reconstruction(
        geom_npz_path=processed_dir / "airfoil_geometries.npz",
        airfoil_features_df=af_features,
        output_path=figures_dir / "cst_reconstruction_examples.png",
        cst_order=cfg["features"]["cst_order"],
    )
    plot_split_distributions(
        splits_df=splits_df,
        output_path=figures_dir / "split_distributions.png",
    )
    plot_validation_comparison(
        results_json_path=metrics_dir / "phase2_validation_results.json",
        output_path=figures_dir / "phase2_validation_comparison.png",
    )
    plot_validation_parity(
        val_pred_df=val_pred_df,
        output_path=figures_dir / "phase2_validation_parity.png",
    )
    with (metrics_dir / "phase2_validation_results.json").open("r", encoding="utf-8") as f:
        res_meta = json.load(f)
    best_meta = res_meta["best_baseline_summary"]
    best_label = f"{best_meta['model_name']} ({best_meta['representation']})"

    plot_unseen_polar_reconstructions(
        val_pred_df=val_pred_df,
        output_path=figures_dir / "phase2_unseen_polar_curves.png",
        model_label=best_label,
    )

    return {
        "figures": [
            "reports/figures/cst_reconstruction_examples.png",
            "reports/figures/split_distributions.png",
            "reports/figures/phase2_validation_comparison.png",
            "reports/figures/phase2_validation_parity.png",
            "reports/figures/phase2_unseen_polar_curves.png",
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 plots.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(generate_all_phase2_plots(args.config), indent=2))


if __name__ == "__main__":
    main()
