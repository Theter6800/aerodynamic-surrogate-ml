"""Phase 2 tabular baseline models and geometry representation ablations.

Trains models strictly on the grouped `train` partition and evaluates them
strictly on the unseen-airfoil `val` partition. The `test` partition is
intentionally untouched and reserved for final evaluation in Phase 3.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.evaluation.metrics import compute_aerodynamic_metrics
from src.features.build_features import (
    assemble_split_dataframe,
    extract_xy,
    get_feature_columns,
    get_project_root,
    load_phase2_config,
)


def fit_predict_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[Any, np.ndarray, float]:
    """Fit StandardScaler + MultiOutput Ridge on train split and predict on val."""
    t0 = time.perf_counter()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", MultiOutputRegressor(Ridge(alpha=alpha))),
        ]
    )
    pipe.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0
    y_val_pred = pipe.predict(X_val)
    return pipe, y_val_pred, train_sec


def fit_predict_per_target_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    xgb_params: Dict[str, Any],
    seed: int = 42,
    log_transform_cd: bool = False,
) -> Tuple[List[XGBRegressor], np.ndarray, float]:
    """Fit independent XGBoost regressors for Cl, Cd (optional log10), and Cm."""
    t0 = time.perf_counter()
    models: List[XGBRegressor] = []
    preds = []

    for col_idx in range(y_train.shape[1]):
        yt_train = y_train[:, col_idx]
        if col_idx == 1 and log_transform_cd:
            yt_train_fit = np.log10(np.clip(yt_train, 1e-6, None))
        else:
            yt_train_fit = yt_train

        reg = XGBRegressor(
            n_estimators=xgb_params["n_estimators"],
            max_depth=xgb_params["max_depth"],
            learning_rate=xgb_params["learning_rate"],
            subsample=xgb_params["subsample"],
            colsample_bytree=xgb_params["colsample_bytree"],
            reg_lambda=xgb_params["reg_lambda"],
            tree_method=xgb_params["tree_method"],
            n_jobs=xgb_params["n_jobs"],
            random_state=seed + col_idx,
        )
        reg.fit(X_train, yt_train_fit)
        models.append(reg)

        yp_val = reg.predict(X_val)
        if col_idx == 1 and log_transform_cd:
            yp_val = np.power(10.0, yp_val)
        preds.append(yp_val)

    train_sec = time.perf_counter() - t0
    return models, np.column_stack(preds), train_sec


def fit_predict_per_target_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    rf_params: Dict[str, Any],
    seed: int = 42,
    log_transform_cd: bool = True,
) -> Tuple[List[RandomForestRegressor], np.ndarray, float]:
    """Fit RandomForest regressors for Cl, Cd (log10), and Cm."""
    t0 = time.perf_counter()
    models: List[RandomForestRegressor] = []
    preds = []

    for col_idx in range(y_train.shape[1]):
        yt_train = y_train[:, col_idx]
        if col_idx == 1 and log_transform_cd:
            yt_train_fit = np.log10(np.clip(yt_train, 1e-6, None))
        else:
            yt_train_fit = yt_train

        reg = RandomForestRegressor(
            n_estimators=rf_params["n_estimators"],
            max_depth=rf_params["max_depth"],
            min_samples_leaf=rf_params["min_samples_leaf"],
            n_jobs=rf_params["n_jobs"],
            random_state=seed + col_idx,
        )
        reg.fit(X_train, yt_train_fit)
        models.append(reg)

        yp_val = reg.predict(X_val)
        if col_idx == 1 and log_transform_cd:
            yp_val = np.power(10.0, yp_val)
        preds.append(yp_val)

    train_sec = time.perf_counter() - t0
    return models, np.column_stack(preds), train_sec


def run_phase2_baselines(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run Phase 2 representation ablations and baseline comparisons on validation set."""
    root = get_project_root()
    cfg = load_phase2_config(config_path)
    paths = cfg["paths"]
    seed = cfg["project"]["random_seed"]
    target_cols = tuple(cfg["features"]["targets"])

    processed_dir = root / paths["processed_dir"]
    models_dir = root / paths["models_dir"]
    metrics_dir = root / paths["metrics_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    polars_core = pd.read_parquet(processed_dir / "polars_core.parquet")
    af_features = pd.read_parquet(processed_dir / "airfoil_features.parquet")

    train_df = assemble_split_dataframe(polars_core, af_features, "train")
    val_df = assemble_split_dataframe(polars_core, af_features, "val")

    # Verify zero airfoil overlap between train and val
    assert set(train_df["file_stem"]).isdisjoint(set(val_df["file_stem"]))

    experiments: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_bundle: Optional[Dict[str, Any]] = None
    best_val_pred: Optional[np.ndarray] = None

    # 1. Geometry Representation Ablation (Ridge + XGBoost with log10 Cd)
    representations = ["descriptors", "pca_descriptors", "cst_descriptors"]
    for rep in representations:
        feat_cols = get_feature_columns(af_features, rep)
        X_train, y_train = extract_xy(train_df, feat_cols, target_cols)
        X_val, y_val = extract_xy(val_df, feat_cols, target_cols)

        # Ridge baseline
        _, y_val_ridge, sec_ridge = fit_predict_ridge(
            X_train, y_train, X_val, alpha=cfg["models"]["ridge"]["alpha"]
        )
        m_ridge = compute_aerodynamic_metrics(y_val, y_val_ridge, target_cols)
        experiments.append(
            {
                "model": "Ridge",
                "representation": rep,
                "n_features": len(feat_cols),
                "cd_transform": "linear",
                "train_seconds": round(sec_ridge, 3),
                "val_metrics": m_ridge,
            }
        )

        # XGBoost (log10 Cd)
        xgb_models, y_val_xgb, sec_xgb = fit_predict_per_target_xgboost(
            X_train,
            y_train,
            X_val,
            xgb_params=cfg["models"]["xgboost"],
            seed=seed,
            log_transform_cd=True,
        )
        m_xgb = compute_aerodynamic_metrics(y_val, y_val_xgb, target_cols)
        experiments.append(
            {
                "model": "XGBoost",
                "representation": rep,
                "n_features": len(feat_cols),
                "cd_transform": "log10",
                "train_seconds": round(sec_xgb, 3),
                "val_metrics": m_xgb,
            }
        )

        # Track best model by normalized multi-target RMSE proxy (or Cd drag counts + Cl MAE)
        composite_err = m_xgb["Cl"]["rmse"] + 10.0 * m_xgb["Cd"]["rmse"] + 2.0 * m_xgb["Cm"]["rmse"]
        if composite_err < best_score:
            best_score = composite_err
            best_val_pred = y_val_xgb
            best_bundle = {
                "model_name": "XGBoost_log10Cd",
                "representation": rep,
                "feature_cols": feat_cols,
                "target_cols": list(target_cols),
                "log_transform_cd": True,
                "models": xgb_models,
            }

    # 2. Target-transform ablation on CST + Descriptors (linear Cd vs log10 Cd)
    cst_cols = get_feature_columns(af_features, "cst_descriptors")
    X_train_cst, y_train_cst = extract_xy(train_df, cst_cols, target_cols)
    X_val_cst, y_val_cst = extract_xy(val_df, cst_cols, target_cols)

    _, y_val_xgb_lin, sec_xgb_lin = fit_predict_per_target_xgboost(
        X_train_cst,
        y_train_cst,
        X_val_cst,
        xgb_params=cfg["models"]["xgboost"],
        seed=seed,
        log_transform_cd=False,
    )
    experiments.append(
        {
            "model": "XGBoost",
            "representation": "cst_descriptors",
            "n_features": len(cst_cols),
            "cd_transform": "linear",
            "train_seconds": round(sec_xgb_lin, 3),
            "val_metrics": compute_aerodynamic_metrics(y_val_cst, y_val_xgb_lin, target_cols),
        }
    )

    # 3. Random Forest baseline on CST + Descriptors (log10 Cd)
    _, y_val_rf, sec_rf = fit_predict_per_target_rf(
        X_train_cst,
        y_train_cst,
        X_val_cst,
        rf_params=cfg["models"]["random_forest"],
        seed=seed,
        log_transform_cd=True,
    )
    experiments.append(
        {
            "model": "RandomForest",
            "representation": "cst_descriptors",
            "n_features": len(cst_cols),
            "cd_transform": "log10",
            "train_seconds": round(sec_rf, 3),
            "val_metrics": compute_aerodynamic_metrics(y_val_cst, y_val_rf, target_cols),
        }
    )

    assert best_bundle is not None and best_val_pred is not None
    joblib.dump(best_bundle, models_dir / "phase2_best_baseline.joblib")

    # Save validation predictions for diagnostic plotting (no test data touched!)
    val_pred_df = val_df[["file_stem", "airfoil_name", "alpha", "Re", "Ncrit", "Cl", "Cd", "Cm"]].copy()
    val_pred_df["Cl_pred"] = best_val_pred[:, 0]
    val_pred_df["Cd_pred"] = best_val_pred[:, 1]
    val_pred_df["Cm_pred"] = best_val_pred[:, 2]
    val_pred_df.to_parquet(processed_dir / "val_predictions_best_baseline.parquet", index=False)

    output = {
        "n_train_rows": int(len(train_df)),
        "n_train_airfoils": int(train_df["file_stem"].nunique()),
        "n_val_rows": int(len(val_df)),
        "n_val_airfoils": int(val_df["file_stem"].nunique()),
        "test_set_touched": False,
        "best_baseline_summary": {
            "model_name": best_bundle["model_name"],
            "representation": best_bundle["representation"],
            "n_features": len(best_bundle["feature_cols"]),
        },
        "experiments": experiments,
    }
    with (metrics_dir / "phase2_validation_results.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Phase 2 tabular baselines on validation set.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    res = run_phase2_baselines(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
