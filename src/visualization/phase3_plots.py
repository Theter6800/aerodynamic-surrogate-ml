"""Phase 3 visualizations: device benchmark, learning curves, validation comparison,
held-out test parity, and unseen-test airfoil polar curve reconstructions.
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

from src.models.train_nn import get_project_root, load_phase3_config


sns.set_theme(style="whitegrid", context="notebook")


def plot_device_benchmark_and_curves(val_json: Dict[str, Any], output_path: Path) -> None:
    """Plot CPU vs MPS epoch speed benchmark and neural training trajectories."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

    # 1. CPU vs MPS epoch timing
    bench = val_json["device_benchmark"]["device_benchmarks"]
    devs = list(bench.keys())
    times = [bench[d]["mean_epoch_sec"] for d in devs]
    sns.barplot(x=devs, y=times, hue=devs, palette=["#1f77b4", "#2ca02c"][: len(devs)], legend=False, ax=axes[0])
    for i, t in enumerate(times):
        axes[0].text(i, t, f"{t:.2f}s/ep", ha="center", va="bottom", fontsize=9)
    axes[0].set_title(f"PyTorch ResNetMLP Benchmark (Selected: {val_json['device_benchmark']['selected_device'].upper()})")
    axes[0].set_xlabel("Device")
    axes[0].set_ylabel("Mean Seconds per Epoch")

    # 2. Validation Cl RMSE trajectory
    for name, color in [
        ("ResNetMLP_Hybrid_Huber", "#1f77b4"),
        ("ResNetMLP_Hybrid_MSE", "#ff7f0e"),
        ("AirfoilConv1D_Huber", "#2ca02c"),
    ]:
        hist = pd.DataFrame(val_json["training_histories"][name])
        axes[1].plot(hist["epoch"], hist["val_cl_rmse"], label=name, color=color, lw=1.8)
    axes[1].set_title("Validation Lift RMSE vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Cl RMSE")
    axes[1].legend(fontsize=8)

    # 3. Validation Drag Counts MAE trajectory
    for name, color in [
        ("ResNetMLP_Hybrid_Huber", "#1f77b4"),
        ("ResNetMLP_Hybrid_MSE", "#ff7f0e"),
        ("AirfoilConv1D_Huber", "#2ca02c"),
    ]:
        hist = pd.DataFrame(val_json["training_histories"][name])
        axes[2].plot(hist["epoch"], hist["val_cd_counts_mae"], label=name, color=color, lw=1.8)
    axes[2].set_title("Validation Drag Error (Counts) vs. Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Val Cd MAE (Counts, 1e-4)")
    axes[2].legend(fontsize=8)

    fig.suptitle("Phase 3 Hardware Selection & PyTorch Convergence", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_val_comparison(p2_json: Dict[str, Any], p3_json: Dict[str, Any], output_path: Path) -> None:
    """Compare best Phase 2 baselines against all Phase 3 models on validation set."""
    rows = []
    # Include top Phase 2 models
    for exp in p2_json["experiments"]:
        if exp["model"] == "XGBoost" and exp["cd_transform"] == "log10":
            vm = exp["val_metrics"]
            rows.append(
                {
                    "name": f"P2 XGBoost ({exp['representation']})",
                    "cl_rmse": vm["Cl"]["rmse"],
                    "cd_counts": vm["Cd"]["drag_counts_mae"],
                    "cm_rmse": vm["Cm"]["rmse"],
                }
            )
    for cand in p3_json["candidates"]:
        vm = cand["val_metrics"]
        rows.append(
            {
                "name": f"P3 {cand['name']}",
                "cl_rmse": vm["Cl"]["rmse"],
                "cd_counts": vm["Cd"]["drag_counts_mae"],
                "cm_rmse": vm["Cm"]["rmse"],
            }
        )
    df = pd.DataFrame(rows)
    y_pos = np.arange(len(df))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    axes[0].barh(y_pos, df["cl_rmse"], color="#1f77b4")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df["name"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Val Cl RMSE")
    axes[0].set_title("Lift Error (Lower = Better)")

    axes[1].barh(y_pos, df["cd_counts"], color="#d62728")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Val Cd MAE (Drag Counts)")
    axes[1].set_title("Drag Error (Lower = Better)")

    axes[2].barh(y_pos, df["cm_rmse"], color="#9467bd")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Val Cm RMSE")
    axes[2].set_title("Pitching Moment Error (Lower = Better)")

    fig.suptitle("Phase 2 vs. Phase 3 Unseen-Airfoil Validation Benchmark", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test_parity_and_regimes(
    test_pred_df: pd.DataFrame,
    final_json: Dict[str, Any],
    output_path: Path,
) -> None:
    """Plot final held-out test parity (Cl, Cd, Cm) and error by Reynolds number."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    # Top row: parity plots
    for ax, (tc, pc, title) in zip(
        axes[0],
        [("Cl", "Cl_pred", "Test Lift (CL)"), ("Cd", "Cd_pred", "Test Drag (CD)"), ("Cm", "Cm_pred", "Test Moment (Cm)")],
    ):
        yt = test_pred_df[tc].to_numpy()
        yp = test_pred_df[pc].to_numpy()
        lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        hb = ax.hexbin(yt, yp, gridsize=65, bins="log", cmap="viridis", mincnt=1)
        ax.plot([lo, hi], [lo, hi], color="red", lw=1.4, ls="--")
        ax.set_xlabel(f"XFOIL True {tc}")
        ax.set_ylabel(f"Predicted {tc}")
        ax.set_title(title)
        fig.colorbar(hb, ax=ax, label="log10(count)")

    # Bottom row: breakdown by Re
    re_data = final_json["winner_breakdown_by_re"]
    re_labels = list(re_data.keys())
    cl_mae_re = [re_data[r]["metrics"]["Cl"]["mae"] for r in re_labels]
    cd_cnt_re = [re_data[r]["metrics"]["Cd"]["drag_counts_mae"] for r in re_labels]
    cm_mae_re = [re_data[r]["metrics"]["Cm"]["mae"] for r in re_labels]

    sns.barplot(x=re_labels, y=cl_mae_re, color="#1f77b4", ax=axes[1, 0])
    axes[1, 0].set_title("Test Cl MAE by Reynolds Number")
    axes[1, 0].set_xlabel("Re")
    axes[1, 0].set_ylabel("Cl MAE")

    sns.barplot(x=re_labels, y=cd_cnt_re, color="#d62728", ax=axes[1, 1])
    axes[1, 1].set_title("Test Drag Error (Counts) by Reynolds Number")
    axes[1, 1].set_xlabel("Re")
    axes[1, 1].set_ylabel("Cd MAE (Drag Counts)")

    sns.barplot(x=re_labels, y=cm_mae_re, color="#9467bd", ax=axes[1, 2])
    axes[1, 2].set_title("Test Cm MAE by Reynolds Number")
    axes[1, 2].set_xlabel("Re")
    axes[1, 2].set_ylabel("Cm MAE")

    fig.suptitle(
        f"Held-Out Unseen Test Evaluation ({final_json['n_test_airfoils']} Airfoils, {final_json['n_test_rows']:,} Rows): {final_json['locked_winner_from_val']}",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test_unseen_polars(
    test_pred_df: pd.DataFrame,
    winner_name: str,
    output_path: Path,
) -> None:
    """Plot predicted vs XFOIL polar curves for 4 held-out unseen test airfoils."""
    sub = test_pred_df[np.isclose(test_pred_df["Ncrit"], 9.0)]
    cov = sub.groupby("file_stem")["Re"].agg(["nunique", "size"]).sort_values(["nunique", "size"], ascending=False)
    stems = cov.head(4).index.tolist()

    fig, axes = plt.subplots(len(stems), 4, figsize=(18, 3.6 * len(stems)), constrained_layout=True)
    if len(stems) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, stem in enumerate(stems):
        af_df = sub[sub["file_stem"] == stem]
        af_name = str(af_df["airfoil_name"].iloc[0])[:26]
        for re_v, col in [(100000.0, "#1f77b4"), (500000.0, "#2ca02c"), (1000000.0, "#d62728")]:
            grp = af_df[np.isclose(af_df["Re"], re_v)].sort_values("alpha")
            if grp.empty:
                continue
            axes[r_idx, 0].plot(grp["alpha"], grp["Cl"], color=col, lw=1.8, label=f"XFOIL Re={re_v:.0e}")
            axes[r_idx, 0].plot(grp["alpha"], grp["Cl_pred"], color=col, lw=1.5, ls="--", label=f"Pred Re={re_v:.0e}")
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

    fig.suptitle(f"Held-Out Unseen Test Airfoils: True XFOIL (solid) vs. {winner_name} (dashed), Ncrit=9", fontsize=13, y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_phase3_plots(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate all Phase 3 figures."""
    root = get_project_root()
    cfg = load_phase3_config(config_path)
    paths = cfg["paths"]
    processed_dir = root / paths["processed_dir"]
    metrics_dir = root / paths["metrics_dir"]
    figures_dir = root / paths["figures_dir"]

    with (metrics_dir / "phase2_validation_results.json").open("r", encoding="utf-8") as f:
        p2_json = json.load(f)
    with (metrics_dir / "phase3_validation_results.json").open("r", encoding="utf-8") as f:
        p3_json = json.load(f)
    with (metrics_dir / "phase3_final_test_results.json").open("r", encoding="utf-8") as f:
        final_json = json.load(f)

    test_pred_df = pd.read_parquet(processed_dir / "test_predictions_final.parquet")

    plot_device_benchmark_and_curves(p3_json, figures_dir / "phase3_device_benchmark_and_loss.png")
    plot_val_comparison(p2_json, p3_json, figures_dir / "phase3_val_model_comparison.png")
    plot_test_parity_and_regimes(test_pred_df, final_json, figures_dir / "phase3_test_parity_and_residuals.png")
    plot_test_unseen_polars(
        test_pred_df,
        final_json["locked_winner_from_val"],
        figures_dir / "phase3_test_unseen_polars.png",
    )

    return {
        "figures": [
            "reports/figures/phase3_device_benchmark_and_loss.png",
            "reports/figures/phase3_val_model_comparison.png",
            "reports/figures/phase3_test_parity_and_residuals.png",
            "reports/figures/phase3_test_unseen_polars.png",
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 3 figures.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(generate_all_phase3_plots(args.config), indent=2))


if __name__ == "__main__":
    main()
