"""Final held-out evaluation on the untouched `test` partition (124 unseen airfoils).

Locks model selection strictly from Phase 3 validation results, evaluates once
on held-out `test` and OOD-flow probes, computes regime breakdowns (Re, alpha,
thickness), and measures inference throughput empirically.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import compute_aerodynamic_metrics
from src.features.build_features import assemble_split_dataframe
from src.models.neural_surrogate import AirfoilConvSurrogate, ResNetMLP
from src.models.train_nn import (
    _build_shape_index_tensors,
    get_project_root,
    load_phase3_config,
    scaled_to_physical_targets,
)


def _predict_resnet_mlp(
    ckpt: Dict[str, Any],
    X_scaled: np.ndarray,
    y_scaler: Any,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model = ResNetMLP(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_blocks=ckpt["num_blocks"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            bx = torch.from_numpy(X_scaled[i : i + batch_size]).to(device)
            preds.append(model(bx).cpu().numpy())
    return scaled_to_physical_targets(np.vstack(preds), y_scaler)


def _predict_conv1d(
    ckpt: Dict[str, Any],
    shapes: np.ndarray,
    row_idx: np.ndarray,
    X_tab_scaled: np.ndarray,
    y_scaler: Any,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model = AirfoilConvSurrogate(
        tabular_dim=ckpt["tabular_dim"],
        conv_channels=ckpt["conv_channels"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    shapes_t = torch.from_numpy(shapes).to(device)
    idx_t = torch.from_numpy(row_idx)
    tab_t = torch.from_numpy(X_tab_scaled)

    preds = []
    with torch.no_grad():
        for i in range(0, len(X_tab_scaled), batch_size):
            b_af = idx_t[i : i + batch_size].to(device)
            b_tab = tab_t[i : i + batch_size].to(device)
            preds.append(model(shapes_t[b_af], b_tab).cpu().numpy())
    return scaled_to_physical_targets(np.vstack(preds), y_scaler)


def _predict_xgb_list(models: List[Any], X: np.ndarray) -> np.ndarray:
    preds = []
    for col_idx, reg in enumerate(models):
        yp = reg.predict(X)
        if col_idx == 1:
            yp = np.power(10.0, yp)
        preds.append(yp)
    return np.column_stack(preds)


def _blend_preds(p_mlp: np.ndarray, p_xgb: np.ndarray, w_mlp: float) -> np.ndarray:
    out = w_mlp * p_mlp + (1.0 - w_mlp) * p_xgb
    out[:, 1] = np.power(
        10.0,
        w_mlp * np.log10(np.clip(p_mlp[:, 1], 1e-6, None))
        + (1.0 - w_mlp) * np.log10(np.clip(p_xgb[:, 1], 1e-6, None)),
    )
    return out


def run_final_test_evaluation(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run single final evaluation on held-out `test` split and OOD flow probes."""
    root = get_project_root()
    cfg = load_phase3_config(config_path)
    paths = cfg["paths"]
    target_cols = tuple(cfg["features"]["targets"])

    processed_dir = root / paths["processed_dir"]
    models_dir = root / paths["models_dir"]
    metrics_dir = root / paths["metrics_dir"]

    with (metrics_dir / "phase3_validation_results.json").open("r", encoding="utf-8") as f:
        val_summary = json.load(f)

    # Lock winning model strictly from validation composite score
    def _val_score(c: Dict[str, Any]) -> float:
        vm = c["val_metrics"]
        return float(vm["Cl"]["rmse"] + 10.0 * vm["Cd"]["rmse"] + 2.0 * vm["Cm"]["rmse"])

    locked_winner = min(val_summary["candidates"], key=_val_score)
    device_name = val_summary["device_benchmark"]["selected_device"]
    device = torch.device(device_name)

    polars_core = pd.read_parquet(processed_dir / "polars_core.parquet")
    polars_ood = pd.read_parquet(processed_dir / "polars_ood_flow.parquet")
    af_features = pd.read_parquet(processed_dir / "airfoil_features.parquet")
    geom_npz = np.load(processed_dir / "airfoil_geometries.npz", allow_pickle=True)

    test_df = assemble_split_dataframe(polars_core, af_features, "test")

    bundle = joblib.load(models_dir / "phase3_surrogate_bundle.joblib")
    mlp_ckpt = torch.load(models_dir / "phase3_resnet_mlp.pt", map_location="cpu", weights_only=False)
    cnn_ckpt = torch.load(models_dir / "phase3_conv1d_net.pt", map_location="cpu", weights_only=False)
    p2_bundle = joblib.load(models_dir / "phase2_best_baseline.joblib")

    hybrid_cols = bundle["hybrid_cols"]
    tab_cols_cnn = bundle["tab_cols_cnn"]
    x_scaler_hyb = bundle["x_scaler_hyb"]
    x_scaler_cnn = bundle["x_scaler_cnn"]
    y_scaler = bundle["y_scaler"]
    w_mlp = float(bundle["ensemble_weight_mlp"])

    X_test_hyb = test_df[hybrid_cols].to_numpy(dtype=np.float32)
    X_test_hyb_s = x_scaler_hyb.transform(X_test_hyb).astype(np.float32)
    X_test_cnn_s = x_scaler_cnn.transform(test_df[tab_cols_cnn].to_numpy(dtype=np.float32)).astype(np.float32)
    X_test_p2 = test_df[p2_bundle["feature_cols"]].to_numpy(dtype=np.float32)
    y_test_phys = test_df[list(target_cols)].to_numpy(dtype=np.float64)

    test_shapes, test_row_idx = _build_shape_index_tensors(test_df, geom_npz)

    pred_p2 = _predict_xgb_list(p2_bundle["models"], X_test_p2)
    pred_mlp = _predict_resnet_mlp(mlp_ckpt, X_test_hyb_s, y_scaler, device)
    pred_cnn = _predict_conv1d(cnn_ckpt, test_shapes, test_row_idx, X_test_cnn_s, y_scaler, device)
    pred_xgb = _predict_xgb_list(bundle["xgb_models"], X_test_hyb)
    pred_ens = _blend_preds(pred_mlp, pred_xgb, w_mlp)

    # Select winning prediction matrix according to val winner family
    winner_name = locked_winner["name"]
    if winner_name.startswith("Ensemble_"):
        pred_winner = pred_ens
    elif winner_name == "XGBoost_Hybrid_Tuned":
        pred_winner = pred_xgb
    elif winner_name == "AirfoilConv1D_Huber":
        pred_winner = pred_cnn
    else:
        pred_winner = pred_mlp

    test_benchmarks = {
        "Phase2_Best_Baseline": compute_aerodynamic_metrics(y_test_phys, pred_p2),
        bundle["best_mlp_name"]: compute_aerodynamic_metrics(y_test_phys, pred_mlp),
        "AirfoilConv1D_Huber": compute_aerodynamic_metrics(y_test_phys, pred_cnn),
        "XGBoost_Hybrid_Tuned": compute_aerodynamic_metrics(y_test_phys, pred_xgb),
        f"Ensemble_w{w_mlp:.1f}": compute_aerodynamic_metrics(y_test_phys, pred_ens),
    }

    # Stratified breakdown of locked winner across Re, alpha regime, and thickness
    by_re = {}
    for re_val in sorted(test_df["Re"].unique()):
        mask = np.isclose(test_df["Re"].to_numpy(), re_val)
        by_re[f"{re_val:.0f}"] = {
            "n_rows": int(mask.sum()),
            "metrics": compute_aerodynamic_metrics(y_test_phys[mask], pred_winner[mask]),
        }

    alpha_abs = np.abs(test_df["alpha"].to_numpy())
    by_alpha_regime = {
        "attached_core (|alpha|<=8)": {
            "n_rows": int(np.sum(alpha_abs <= 8.0)),
            "metrics": compute_aerodynamic_metrics(y_test_phys[alpha_abs <= 8.0], pred_winner[alpha_abs <= 8.0]),
        },
        "high_alpha_stall (|alpha|>8)": {
            "n_rows": int(np.sum(alpha_abs > 8.0)),
            "metrics": compute_aerodynamic_metrics(y_test_phys[alpha_abs > 8.0], pred_winner[alpha_abs > 8.0]),
        },
    }

    tc = test_df["max_thickness_c"].to_numpy()
    by_thickness = {}
    for label, mask in [
        ("thin (t/c<10%)", tc < 0.10),
        ("medium (10%<=t/c<=16%)", (tc >= 0.10) & (tc <= 0.16)),
        ("thick (t/c>16%)", tc > 0.16),
    ]:
        by_thickness[label] = {
            "n_rows": int(mask.sum()),
            "metrics": compute_aerodynamic_metrics(y_test_phys[mask], pred_winner[mask]),
        }

    # OOD flow regime probe on unseen validation airfoils (49 rows)
    ood_val_df = assemble_split_dataframe(polars_ood, af_features, "val")
    ood_probe: Dict[str, Any] = {"n_val_ood_rows": int(len(ood_val_df))}
    if not ood_val_df.empty:
        X_ood_s = x_scaler_hyb.transform(ood_val_df[hybrid_cols].to_numpy(dtype=np.float32)).astype(np.float32)
        X_ood_raw = ood_val_df[hybrid_cols].to_numpy(dtype=np.float32)
        y_ood_phys = ood_val_df[list(target_cols)].to_numpy(dtype=np.float64)
        ood_mlp = _predict_resnet_mlp(mlp_ckpt, X_ood_s, y_scaler, device)
        ood_xgb = _predict_xgb_list(bundle["xgb_models"], X_ood_raw)
        ood_ens = _blend_preds(ood_mlp, ood_xgb, w_mlp)
        ood_pred = ood_ens if winner_name.startswith("Ensemble_") else ood_mlp
        ood_probe["val_ood_metrics"] = compute_aerodynamic_metrics(y_ood_phys, ood_pred)

    # Measure empirical inference latency on 10,000 queries
    n_bench = min(10000, len(X_test_hyb_s))
    Xb_s = X_test_hyb_s[:n_bench]
    Xb_raw = X_test_hyb[:n_bench]
    mlp_model = ResNetMLP(
        in_dim=mlp_ckpt["in_dim"],
        hidden_dim=mlp_ckpt["hidden_dim"],
        num_blocks=mlp_ckpt["num_blocks"],
        dropout=mlp_ckpt["dropout"],
    ).to(device)
    mlp_model.load_state_dict(mlp_ckpt["state_dict"])
    mlp_model.eval()
    bx = torch.from_numpy(Xb_s).to(device)
    with torch.no_grad():
        _ = mlp_model(bx)  # warmup
        if device_name == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        _ = mlp_model(bx)
        if device_name == "mps":
            torch.mps.synchronize()
        mlp_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = _predict_xgb_list(bundle["xgb_models"], Xb_raw)
    xgb_ms = (time.perf_counter() - t1) * 1000.0

    # Persist test predictions for Phase 3 plots
    test_pred_df = test_df[["file_stem", "airfoil_name", "alpha", "Re", "Ncrit", "Cl", "Cd", "Cm"]].copy()
    test_pred_df["Cl_pred"] = pred_winner[:, 0]
    test_pred_df["Cd_pred"] = pred_winner[:, 1]
    test_pred_df["Cm_pred"] = pred_winner[:, 2]
    test_pred_df.to_parquet(processed_dir / "test_predictions_final.parquet", index=False)

    final_report = {
        "locked_winner_from_val": winner_name,
        "device_used": device_name,
        "n_test_airfoils": int(test_df["file_stem"].nunique()),
        "n_test_rows": int(len(test_df)),
        "test_benchmarks": test_benchmarks,
        "winner_breakdown_by_re": by_re,
        "winner_breakdown_by_alpha": by_alpha_regime,
        "winner_breakdown_by_thickness": by_thickness,
        "ood_flow_probe": ood_probe,
        "inference_latency_10k_queries_ms": {
            "resnet_mlp_ms": round(mlp_ms, 2),
            "xgboost_hybrid_ms": round(xgb_ms, 2),
            "total_ensemble_ms": round(mlp_ms + xgb_ms, 2),
            "queries_per_sec_ensemble": round(n_bench / ((mlp_ms + xgb_ms) / 1000.0), 1),
        },
    }

    with (metrics_dir / "phase3_final_test_results.json").open("w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single final evaluation on held-out test set.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_final_test_evaluation(args.config), indent=2))


if __name__ == "__main__":
    main()
