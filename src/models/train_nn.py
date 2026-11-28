"""Phase 3 model training, CPU vs. MPS benchmarking, and validation selection.

Trains independent neural surrogates (ResNetMLP, AirfoilConvSurrogate) and a
hybrid-feature XGBoost baseline strictly on `train`, tuning and selecting the
winning model/ensemble strictly on `val`. The `test` split is untouched here.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from src.evaluation.metrics import compute_aerodynamic_metrics
from src.features.build_features import (
    DESCRIPTOR_COLS,
    FLOW_COLS,
    assemble_split_dataframe,
    get_feature_columns,
)
from src.models.neural_surrogate import AirfoilConvSurrogate, ResNetMLP


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_phase3_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load Phase 3 YAML configuration."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase3_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_deterministic_seed(seed: int) -> None:
    """Set NumPy and PyTorch random seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_hybrid_feature_columns(af_features_df: pd.DataFrame) -> List[str]:
    """Return combined CST + train-only PCA + physical descriptors + flow columns."""
    cst_cols = [c for c in af_features_df.columns if c.startswith("cst_u_") or c.startswith("cst_l_")] + [
        "cst_y_te_upper",
        "cst_y_te_lower",
    ]
    pca_cols = [c for c in af_features_df.columns if c.startswith("pca_")]
    return cst_cols + pca_cols + list(DESCRIPTOR_COLS) + list(FLOW_COLS)


def targets_to_scaled_space(
    y_phys: np.ndarray,
    y_scaler: Optional[StandardScaler] = None,
    fit: bool = False,
) -> Tuple[np.ndarray, StandardScaler]:
    """Convert physical [Cl, Cd, Cm] -> standardized [Cl, log10(Cd), Cm]."""
    y_trans = y_phys.copy().astype(np.float64)
    y_trans[:, 1] = np.log10(np.clip(y_trans[:, 1], 1e-6, None))
    if fit:
        y_scaler = StandardScaler()
        y_scaled = y_scaler.fit_transform(y_trans)
    else:
        assert y_scaler is not None
        y_scaled = y_scaler.transform(y_trans)
    return y_scaled.astype(np.float32), y_scaler


def scaled_to_physical_targets(y_scaled: np.ndarray, y_scaler: StandardScaler) -> np.ndarray:
    """Invert standardized [Cl, log10(Cd), Cm] back to physical [Cl, Cd, Cm]."""
    y_trans = y_scaler.inverse_transform(y_scaled)
    y_phys = y_trans.copy()
    y_phys[:, 1] = np.power(10.0, np.clip(y_phys[:, 1], -6.0, 2.0))
    return y_phys


def benchmark_cpu_vs_mps(
    X_train_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure training throughput on CPU vs Apple M1 MPS empirically."""
    bench_cfg = cfg["benchmark"]
    mlp_cfg = cfg["resnet_mlp"]
    bs = int(bench_cfg["batch_size"])
    warmup = int(bench_cfg["warmup_epochs"])
    measure = int(bench_cfg["measure_epochs"])

    devices = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")

    results: Dict[str, Any] = {}
    dataset = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train_scaled))

    for dev_name in devices:
        set_deterministic_seed(seed)
        device = torch.device(dev_name)
        loader = DataLoader(dataset, batch_size=bs, shuffle=True, drop_last=False)
        model = ResNetMLP(
            in_dim=X_train_scaled.shape[1],
            hidden_dim=mlp_cfg["hidden_dim"],
            num_blocks=mlp_cfg["num_blocks"],
            dropout=mlp_cfg["dropout"],
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=mlp_cfg["learning_rate"])
        loss_fn = nn.SmoothL1Loss(beta=mlp_cfg["huber_beta"])

        epoch_times: List[float] = []
        for ep in range(warmup + measure):
            if dev_name == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            model.train()
            for bx, by in loader:
                bx = bx.to(device)
                by = by.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(bx)
                loss = loss_fn(pred, by)
                loss.backward()
                opt.step()
            if dev_name == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            if ep >= warmup:
                epoch_times.append(dt)

        mean_sec = float(np.mean(epoch_times))
        results[dev_name] = {
            "epoch_times_sec": [round(t, 4) for t in epoch_times],
            "mean_epoch_sec": round(mean_sec, 4),
            "samples_per_sec": round(len(X_train_scaled) / mean_sec, 1),
        }

    selected_device = min(results.keys(), key=lambda k: results[k]["mean_epoch_sec"])
    return {
        "batch_size": bs,
        "n_train_samples": int(len(X_train_scaled)),
        "device_benchmarks": results,
        "selected_device": selected_device,
    }


def _evaluate_torch_tabular(
    model: nn.Module,
    X_scaled: np.ndarray,
    y_scaler: StandardScaler,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            bx = torch.from_numpy(X_scaled[i : i + batch_size]).to(device)
            preds.append(model(bx).cpu().numpy())
    return scaled_to_physical_targets(np.vstack(preds), y_scaler)


def train_resnet_mlp(
    X_train_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val_phys: np.ndarray,
    y_scaler: StandardScaler,
    device: torch.device,
    mlp_cfg: Dict[str, Any],
    loss_type: str = "huber",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train ResNetMLP and checkpoint best weights based on validation RMSE."""
    set_deterministic_seed(seed)
    model = ResNetMLP(
        in_dim=X_train_scaled.shape[1],
        hidden_dim=mlp_cfg["hidden_dim"],
        num_blocks=mlp_cfg["num_blocks"],
        dropout=mlp_cfg["dropout"],
    ).to(device)

    train_ds = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train_scaled))
    train_loader = DataLoader(train_ds, batch_size=int(mlp_cfg["batch_size"]), shuffle=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(mlp_cfg["learning_rate"]),
        weight_decay=float(mlp_cfg["weight_decay"]),
    )
    epochs = int(mlp_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    if loss_type == "huber":
        criterion = nn.SmoothL1Loss(beta=float(mlp_cfg["huber_beta"]))
    elif loss_type == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: List[Dict[str, float]] = []

    y_val_scaled_np, _ = targets_to_scaled_space(y_val_phys, y_scaler=y_scaler, fit=False)
    y_val_scaled_t = torch.from_numpy(y_val_scaled_np)

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_seen = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(bx)
            n_seen += len(bx)
        scheduler.step()

        # Validation evaluation
        model.eval()
        val_preds_scaled = []
        with torch.no_grad():
            for i in range(0, len(X_val_scaled), 8192):
                bx = torch.from_numpy(X_val_scaled[i : i + 8192]).to(device)
                val_preds_scaled.append(model(bx).cpu())
        vp_scaled = torch.cat(val_preds_scaled, dim=0)
        val_loss = float(criterion(vp_scaled, y_val_scaled_t).item())

        vp_phys = scaled_to_physical_targets(vp_scaled.numpy(), y_scaler)
        m_val = compute_aerodynamic_metrics(y_val_phys, vp_phys)
        composite = m_val["Cl"]["rmse"] + 10.0 * m_val["Cd"]["rmse"] + 2.0 * m_val["Cm"]["rmse"]

        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss_sum / n_seen,
                "val_loss": val_loss,
                "val_cl_rmse": m_val["Cl"]["rmse"],
                "val_cd_counts_mae": m_val["Cd"]["drag_counts_mae"],
                "val_cm_rmse": m_val["Cm"]["rmse"],
                "composite": composite,
            }
        )

        if composite < best_score:
            best_score = composite
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    val_pred_best = _evaluate_torch_tabular(model, X_val_scaled, y_scaler, device)
    val_metrics = compute_aerodynamic_metrics(y_val_phys, val_pred_best)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 2),
        "history": history,
        "val_pred": val_pred_best,
        "val_metrics": val_metrics,
    }


def _build_shape_index_tensors(
    df_split: pd.DataFrame,
    geom_npz: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map each polar row to its airfoil index and return (airfoil_shapes [N_af, 2, 100], row_af_idx)."""
    stem_to_npz = {str(s): i for i, s in enumerate(geom_npz["file_stems"])}
    unique_stems = df_split["file_stem"].unique().tolist()
    local_map = {s: k for k, s in enumerate(unique_stems)}

    shapes = np.zeros((len(unique_stems), 2, 100), dtype=np.float32)
    for s, k in local_map.items():
        idx = stem_to_npz[str(s)]
        shapes[k, 0, :] = geom_npz["yss"][idx].astype(np.float32)
        shapes[k, 1, :] = geom_npz["yps"][idx].astype(np.float32)

    row_af_idx = df_split["file_stem"].map(local_map).to_numpy(dtype=np.int64)
    return shapes, row_af_idx


def train_conv1d_surrogate(
    train_shapes: np.ndarray,
    train_row_idx: np.ndarray,
    X_train_tab_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    val_shapes: np.ndarray,
    val_row_idx: np.ndarray,
    X_val_tab_scaled: np.ndarray,
    y_val_phys: np.ndarray,
    y_scaler: StandardScaler,
    device: torch.device,
    conv_cfg: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Train dual-branch 1D-CNN + descriptor/flow surrogate on train and evaluate on val."""
    set_deterministic_seed(seed)
    model = AirfoilConvSurrogate(
        tabular_dim=X_train_tab_scaled.shape[1],
        conv_channels=conv_cfg["conv_channels"],
        hidden_dim=conv_cfg["hidden_dim"],
        dropout=conv_cfg["dropout"],
    ).to(device)

    train_shapes_t = torch.from_numpy(train_shapes).to(device)
    val_shapes_t = torch.from_numpy(val_shapes).to(device)

    train_ds = TensorDataset(
        torch.from_numpy(train_row_idx),
        torch.from_numpy(X_train_tab_scaled),
        torch.from_numpy(y_train_scaled),
    )
    train_loader = DataLoader(train_ds, batch_size=int(conv_cfg["batch_size"]), shuffle=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(conv_cfg["learning_rate"]),
        weight_decay=float(conv_cfg["weight_decay"]),
    )
    epochs = int(conv_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=float(conv_cfg["huber_beta"]))

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: List[Dict[str, float]] = []

    val_idx_t = torch.from_numpy(val_row_idx)
    val_tab_t = torch.from_numpy(X_val_tab_scaled)

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for b_af, b_tab, b_y in train_loader:
            b_shape = train_shapes_t[b_af.to(device)]
            b_tab = b_tab.to(device)
            b_y = b_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(b_shape, b_tab)
            loss = criterion(out, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(b_tab)
            n_seen += len(b_tab)
        scheduler.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for i in range(0, len(X_val_tab_scaled), 8192):
                b_af = val_idx_t[i : i + 8192].to(device)
                b_tab = val_tab_t[i : i + 8192].to(device)
                val_preds.append(model(val_shapes_t[b_af], b_tab).cpu().numpy())
        vp_phys = scaled_to_physical_targets(np.vstack(val_preds), y_scaler)
        m_val = compute_aerodynamic_metrics(y_val_phys, vp_phys)
        composite = m_val["Cl"]["rmse"] + 10.0 * m_val["Cd"]["rmse"] + 2.0 * m_val["Cm"]["rmse"]

        history.append(
            {
                "epoch": ep,
                "train_loss": loss_sum / n_seen,
                "val_cl_rmse": m_val["Cl"]["rmse"],
                "val_cd_counts_mae": m_val["Cd"]["drag_counts_mae"],
                "val_cm_rmse": m_val["Cm"]["rmse"],
                "composite": composite,
            }
        )
        if composite < best_score:
            best_score = composite
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)

    model.eval()
    val_preds = []
    with torch.no_grad():
        for i in range(0, len(X_val_tab_scaled), 8192):
            b_af = val_idx_t[i : i + 8192].to(device)
            b_tab = val_tab_t[i : i + 8192].to(device)
            val_preds.append(model(val_shapes_t[b_af], b_tab).cpu().numpy())
    val_pred_best = scaled_to_physical_targets(np.vstack(val_preds), y_scaler)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 2),
        "history": history,
        "val_pred": val_pred_best,
        "val_metrics": compute_aerodynamic_metrics(y_val_phys, val_pred_best),
    }


def train_xgboost_hybrid(
    X_train: np.ndarray,
    y_train_phys: np.ndarray,
    X_val: np.ndarray,
    y_val_phys: np.ndarray,
    xgb_cfg: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Train tuned per-target XGBoost on hybrid CST+PCA+descriptors features."""
    t0 = time.perf_counter()
    models: List[XGBRegressor] = []
    preds = []
    for col_idx in range(3):
        yt_fit = np.log10(np.clip(y_train_phys[:, col_idx], 1e-6, None)) if col_idx == 1 else y_train_phys[:, col_idx]
        reg = XGBRegressor(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            reg_lambda=xgb_cfg["reg_lambda"],
            tree_method=xgb_cfg["tree_method"],
            n_jobs=xgb_cfg["n_jobs"],
            random_state=seed + col_idx,
        )
        reg.fit(X_train, yt_fit)
        models.append(reg)
        yp = reg.predict(X_val)
        if col_idx == 1:
            yp = np.power(10.0, yp)
        preds.append(yp)

    train_sec = time.perf_counter() - t0
    val_pred = np.column_stack(preds)
    return {
        "models": models,
        "train_seconds": round(train_sec, 2),
        "val_pred": val_pred,
        "val_metrics": compute_aerodynamic_metrics(y_val_phys, val_pred),
    }


def run_phase3_training(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run CPU vs MPS benchmark, train Phase 3 models, and select winner on val."""
    root = get_project_root()
    cfg = load_phase3_config(config_path)
    paths = cfg["paths"]
    seed = int(cfg["project"]["random_seed"])
    target_cols = tuple(cfg["features"]["targets"])

    processed_dir = root / paths["processed_dir"]
    models_dir = root / paths["models_dir"]
    metrics_dir = root / paths["metrics_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    polars_core = pd.read_parquet(processed_dir / "polars_core.parquet")
    af_features = pd.read_parquet(processed_dir / "airfoil_features.parquet")
    geom_npz = np.load(processed_dir / "airfoil_geometries.npz", allow_pickle=True)

    train_df = assemble_split_dataframe(polars_core, af_features, "train")
    val_df = assemble_split_dataframe(polars_core, af_features, "val")
    assert set(train_df["file_stem"]).isdisjoint(set(val_df["file_stem"]))

    hybrid_cols = get_hybrid_feature_columns(af_features)
    cst_cols = get_feature_columns(af_features, "cst_descriptors")
    tab_cols_cnn = list(DESCRIPTOR_COLS) + list(FLOW_COLS)

    X_train_hyb = train_df[hybrid_cols].to_numpy(dtype=np.float32)
    X_val_hyb = val_df[hybrid_cols].to_numpy(dtype=np.float32)
    X_train_cst = train_df[cst_cols].to_numpy(dtype=np.float32)
    X_val_cst = val_df[cst_cols].to_numpy(dtype=np.float32)
    X_train_cnn = train_df[tab_cols_cnn].to_numpy(dtype=np.float32)
    X_val_cnn = val_df[tab_cols_cnn].to_numpy(dtype=np.float32)

    y_train_phys = train_df[list(target_cols)].to_numpy(dtype=np.float64)
    y_val_phys = val_df[list(target_cols)].to_numpy(dtype=np.float64)

    # Fit scalers STRICTLY on train split
    x_scaler_hyb = StandardScaler()
    X_train_hyb_s = x_scaler_hyb.fit_transform(X_train_hyb).astype(np.float32)
    X_val_hyb_s = x_scaler_hyb.transform(X_val_hyb).astype(np.float32)

    x_scaler_cst = StandardScaler()
    X_train_cst_s = x_scaler_cst.fit_transform(X_train_cst).astype(np.float32)
    X_val_cst_s = x_scaler_cst.transform(X_val_cst).astype(np.float32)

    x_scaler_cnn = StandardScaler()
    X_train_cnn_s = x_scaler_cnn.fit_transform(X_train_cnn).astype(np.float32)
    X_val_cnn_s = x_scaler_cnn.transform(X_val_cnn).astype(np.float32)

    y_train_scaled, y_scaler = targets_to_scaled_space(y_train_phys, fit=True)

    # 1. Empirical CPU vs MPS benchmark
    bench_report = benchmark_cpu_vs_mps(X_train_hyb_s, y_train_scaled, cfg, seed=seed)
    device = torch.device(bench_report["selected_device"])
    print(f"[Benchmark] Selected device={device} | {bench_report['device_benchmarks']}", flush=True)

    # 2. Train ResNetMLP (Hybrid CST+PCA+Desc, Huber loss)
    print("[Train] ResNetMLP (Hybrid, Huber)...", flush=True)
    res_hyb_huber = train_resnet_mlp(
        X_train_hyb_s, y_train_scaled, X_val_hyb_s, y_val_phys, y_scaler,
        device=device, mlp_cfg=cfg["resnet_mlp"], loss_type="huber", seed=seed,
    )
    print(f"[Done] ResNetMLP (Hybrid, Huber) in {res_hyb_huber['train_seconds']}s | val Cl RMSE={res_hyb_huber['val_metrics']['Cl']['rmse']:.4f}", flush=True)

    # 3. Train ResNetMLP (Hybrid, MSE loss ablation)
    print("[Train] ResNetMLP (Hybrid, MSE)...", flush=True)
    res_hyb_mse = train_resnet_mlp(
        X_train_hyb_s, y_train_scaled, X_val_hyb_s, y_val_phys, y_scaler,
        device=device, mlp_cfg=cfg["resnet_mlp"], loss_type="mse", seed=seed + 10,
    )
    print(f"[Done] ResNetMLP (Hybrid, MSE) in {res_hyb_mse['train_seconds']}s | val Cl RMSE={res_hyb_mse['val_metrics']['Cl']['rmse']:.4f}", flush=True)

    # 4. Train ResNetMLP (CST+Desc only, Huber loss ablation)
    print("[Train] ResNetMLP (CST, Huber)...", flush=True)
    res_cst_huber = train_resnet_mlp(
        X_train_cst_s, y_train_scaled, X_val_cst_s, y_val_phys, y_scaler,
        device=device, mlp_cfg=cfg["resnet_mlp"], loss_type="huber", seed=seed + 20,
    )
    print(f"[Done] ResNetMLP (CST, Huber) in {res_cst_huber['train_seconds']}s | val Cl RMSE={res_cst_huber['val_metrics']['Cl']['rmse']:.4f}", flush=True)

    # 5. Train Dual-Branch 1D-CNN (raw yss/yps + descriptors + flow)
    print("[Train] AirfoilConv1D (Huber)...", flush=True)
    train_shapes, train_row_idx = _build_shape_index_tensors(train_df, geom_npz)
    val_shapes, val_row_idx = _build_shape_index_tensors(val_df, geom_npz)
    res_cnn = train_conv1d_surrogate(
        train_shapes, train_row_idx, X_train_cnn_s, y_train_scaled,
        val_shapes, val_row_idx, X_val_cnn_s, y_val_phys, y_scaler,
        device=device, conv_cfg=cfg["conv1d_net"], seed=seed + 30,
    )
    print(f"[Done] AirfoilConv1D in {res_cnn['train_seconds']}s | val Cl RMSE={res_cnn['val_metrics']['Cl']['rmse']:.4f}", flush=True)

    # 6. Train Tuned XGBoost on Hybrid features (CPU)
    print("[Train] XGBoost Hybrid Tuned...", flush=True)
    res_xgb_hyb = train_xgboost_hybrid(
        X_train_hyb, y_train_phys, X_val_hyb, y_val_phys,
        xgb_cfg=cfg["xgboost_hybrid"], seed=seed,
    )
    print(f"[Done] XGBoost Hybrid in {res_xgb_hyb['train_seconds']}s | val Cl RMSE={res_xgb_hyb['val_metrics']['Cl']['rmse']:.4f}", flush=True)

    # 7. Validation Ensemble Search (Blending best ResNetMLP + Tuned XGBoost in log10-Cd / linear Cl,Cm space)
    best_mlp_res = min(
        [("ResNetMLP_Hybrid_Huber", res_hyb_huber), ("ResNetMLP_Hybrid_MSE", res_hyb_mse)],
        key=lambda item: item[1]["val_metrics"]["Cl"]["rmse"] + 10.0 * item[1]["val_metrics"]["Cd"]["rmse"] + 2.0 * item[1]["val_metrics"]["Cm"]["rmse"],
    )
    mlp_label, mlp_best = best_mlp_res

    def _blend_preds(p_a: np.ndarray, p_b: np.ndarray, w_a: float) -> np.ndarray:
        out = w_a * p_a + (1.0 - w_a) * p_b
        # Geometric average in Cd (linear average in log10(Cd))
        out[:, 1] = np.power(10.0, w_a * np.log10(np.clip(p_a[:, 1], 1e-6, None)) + (1.0 - w_a) * np.log10(np.clip(p_b[:, 1], 1e-6, None)))
        return out

    best_w = 0.5
    best_ens_score = float("inf")
    best_ens_metrics: Dict[str, Any] = {}
    for w in (0.3, 0.4, 0.5, 0.6, 0.7):
        epred = _blend_preds(mlp_best["val_pred"], res_xgb_hyb["val_pred"], w)
        em = compute_aerodynamic_metrics(y_val_phys, epred)
        sc = em["Cl"]["rmse"] + 10.0 * em["Cd"]["rmse"] + 2.0 * em["Cm"]["rmse"]
        if sc < best_ens_score:
            best_ens_score = sc
            best_w = w
            best_ens_metrics = em

    candidates = [
        {
            "name": "ResNetMLP_CST_Huber",
            "family": "PyTorch_ResNetMLP",
            "features": "cst_descriptors (35)",
            "loss": "SmoothL1(beta=0.5)",
            "best_epoch": res_cst_huber["best_epoch"],
            "train_seconds": res_cst_huber["train_seconds"],
            "val_metrics": res_cst_huber["val_metrics"],
        },
        {
            "name": "ResNetMLP_Hybrid_Huber",
            "family": "PyTorch_ResNetMLP",
            "features": f"cst_pca_descriptors ({len(hybrid_cols)})",
            "loss": "SmoothL1(beta=0.5)",
            "best_epoch": res_hyb_huber["best_epoch"],
            "train_seconds": res_hyb_huber["train_seconds"],
            "val_metrics": res_hyb_huber["val_metrics"],
        },
        {
            "name": "ResNetMLP_Hybrid_MSE",
            "family": "PyTorch_ResNetMLP",
            "features": f"cst_pca_descriptors ({len(hybrid_cols)})",
            "loss": "MSE",
            "best_epoch": res_hyb_mse["best_epoch"],
            "train_seconds": res_hyb_mse["train_seconds"],
            "val_metrics": res_hyb_mse["val_metrics"],
        },
        {
            "name": "AirfoilConv1D_Huber",
            "family": "PyTorch_1DCNN",
            "features": "raw_2x100_coords + descriptors + flow",
            "loss": "SmoothL1(beta=0.5)",
            "best_epoch": res_cnn["best_epoch"],
            "train_seconds": res_cnn["train_seconds"],
            "val_metrics": res_cnn["val_metrics"],
        },
        {
            "name": "XGBoost_Hybrid_Tuned",
            "family": "XGBoost_Hist",
            "features": f"cst_pca_descriptors ({len(hybrid_cols)})",
            "loss": "SquaredError (log10 Cd)",
            "best_epoch": None,
            "train_seconds": res_xgb_hyb["train_seconds"],
            "val_metrics": res_xgb_hyb["val_metrics"],
        },
        {
            "name": f"Ensemble_{mlp_label}_XGB_w{best_w:.1f}",
            "family": "Hybrid_Ensemble",
            "features": f"cst_pca_descriptors ({len(hybrid_cols)})",
            "loss": f"blend(w_mlp={best_w:.1f})",
            "best_epoch": None,
            "train_seconds": round(mlp_best["train_seconds"] + res_xgb_hyb["train_seconds"], 2),
            "val_metrics": best_ens_metrics,
        },
    ]

    # Save checkpoints and preprocessing scalers (strictly train-fitted)
    torch.save(
        {
            "model_class": "ResNetMLP",
            "state_dict": {k: v.cpu() for k, v in mlp_best["model"].state_dict().items()},
            "in_dim": len(hybrid_cols),
            "hidden_dim": cfg["resnet_mlp"]["hidden_dim"],
            "num_blocks": cfg["resnet_mlp"]["num_blocks"],
            "dropout": cfg["resnet_mlp"]["dropout"],
            "feature_cols": hybrid_cols,
            "loss_variant": mlp_label,
        },
        models_dir / "phase3_resnet_mlp.pt",
    )
    torch.save(
        {
            "model_class": "AirfoilConvSurrogate",
            "state_dict": {k: v.cpu() for k, v in res_cnn["model"].state_dict().items()},
            "tabular_dim": len(tab_cols_cnn),
            "conv_channels": cfg["conv1d_net"]["conv_channels"],
            "hidden_dim": cfg["conv1d_net"]["hidden_dim"],
            "dropout": cfg["conv1d_net"]["dropout"],
            "tabular_cols": tab_cols_cnn,
        },
        models_dir / "phase3_conv1d_net.pt",
    )
    joblib.dump(
        {
            "x_scaler_hyb": x_scaler_hyb,
            "x_scaler_cnn": x_scaler_cnn,
            "y_scaler": y_scaler,
            "hybrid_cols": hybrid_cols,
            "tab_cols_cnn": tab_cols_cnn,
            "xgb_models": res_xgb_hyb["models"],
            "best_mlp_name": mlp_label,
            "ensemble_weight_mlp": best_w,
        },
        models_dir / "phase3_surrogate_bundle.joblib",
    )

    val_summary = {
        "device_benchmark": bench_report,
        "test_set_touched": False,
        "n_train_rows": int(len(train_df)),
        "n_val_rows": int(len(val_df)),
        "candidates": candidates,
        "training_histories": {
            "ResNetMLP_Hybrid_Huber": res_hyb_huber["history"],
            "ResNetMLP_Hybrid_MSE": res_hyb_mse["history"],
            "AirfoilConv1D_Huber": res_cnn["history"],
        },
    }
    with (metrics_dir / "phase3_validation_results.json").open("w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    return val_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU/MPS and train Phase 3 surrogates.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    res = run_phase3_training(args.config)
    compact = {k: v for k, v in res.items() if k != "training_histories"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
