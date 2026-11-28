"""Evaluation metrics for 2D airfoil aerodynamic surrogate models."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_aerodynamic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str] = ("Cl", "Cd", "Cm"),
) -> Dict[str, Dict[str, float]]:
    """Compute MAE, RMSE, R2, MedAE, and drag counts for each aerodynamic target."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    results: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(target_names):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        err = yp - yt
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        r2 = float(r2_score(yt, yp))
        medae = float(np.median(np.abs(err)))
        max_abs = float(np.max(np.abs(err)))

        metrics: Dict[str, float] = {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "medae": medae,
            "max_abs_err": max_abs,
        }
        if name.lower() == "cd":
            metrics["drag_counts_mae"] = mae * 1e4
            metrics["drag_counts_medae"] = medae * 1e4
            pos = yt > 1e-6
            if np.any(pos):
                metrics["mape_pct"] = float(np.mean(np.abs(err[pos]) / yt[pos]) * 100.0)
            metrics["non_positive_pred_count"] = int(np.sum(yp <= 0.0))

        results[name] = metrics

    return results
