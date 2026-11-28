"""Automated Phase 3 tests for neural surrogates, target transforms,
checkpoint loading, and held-out test evaluation integrity.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import torch

from src.models.neural_surrogate import AirfoilConvSurrogate, ResNetMLP
from src.models.train_nn import (
    get_project_root,
    load_phase3_config,
    scaled_to_physical_targets,
    targets_to_scaled_space,
)


ROOT = get_project_root()
CFG = load_phase3_config()
MODELS_DIR = ROOT / CFG["paths"]["models_dir"]
METRICS_DIR = ROOT / CFG["paths"]["metrics_dir"]


def test_resnet_mlp_forward_and_gradients() -> None:
    """Verify ResNetMLP forward output shape and gradient propagation."""
    model = ResNetMLP(in_dim=51, out_dim=3, hidden_dim=64, num_blocks=2, dropout=0.05)
    x = torch.randn(16, 51)
    y = model(x)
    assert y.shape == (16, 3)
    loss = y.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_conv1d_surrogate_forward_and_gradients() -> None:
    """Verify AirfoilConvSurrogate handles (B, 2, 100) geometry + tabular inputs."""
    model = AirfoilConvSurrogate(tabular_dim=17, out_dim=3, conv_channels=(16, 32, 48), hidden_dim=64)
    seq = torch.randn(8, 2, 100)
    tab = torch.randn(8, 17)
    y = model(seq, tab)
    assert y.shape == (8, 3)
    y.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_target_scaling_roundtrip_and_positivity() -> None:
    """Verify [Cl, log10(Cd), Cm] scaling round-trips accurately and enforces Cd > 0."""
    y_phys = np.array([[0.5, 0.012, -0.04], [-0.3, 0.045, 0.02], [1.4, 0.085, -0.11]])
    y_scaled, scaler = targets_to_scaled_space(y_phys, fit=True)
    y_rec = scaled_to_physical_targets(y_scaled, scaler)
    assert np.allclose(y_phys, y_rec, atol=1e-6)

    # Extreme negative scaled prediction must still invert to strictly positive Cd
    extreme = np.array([[-2.0, -50.0, 0.0]])
    y_ext = scaled_to_physical_targets(extreme, scaler)
    assert y_ext[0, 1] > 0.0


def test_phase3_saved_checkpoints_and_final_metrics() -> None:
    """Verify Phase 3 checkpoints, bundle, validation benchmark, and final test metrics exist."""
    val_res_path = METRICS_DIR / "phase3_validation_results.json"
    test_res_path = METRICS_DIR / "phase3_final_test_results.json"
    assert val_res_path.exists()
    assert test_res_path.exists()

    with val_res_path.open("r", encoding="utf-8") as f:
        val_res = json.load(f)
    assert val_res["test_set_touched"] is False
    assert "selected_device" in val_res["device_benchmark"]

    with test_res_path.open("r", encoding="utf-8") as f:
        test_res = json.load(f)
    assert test_res["n_test_airfoils"] == 124
    assert test_res["n_test_rows"] == 116717

    ckpt = torch.load(MODELS_DIR / "phase3_resnet_mlp.pt", map_location="cpu", weights_only=False)
    bundle = joblib.load(MODELS_DIR / "phase3_surrogate_bundle.joblib")
    model = ResNetMLP(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_blocks=ckpt["num_blocks"],
        dropout=ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        out_scaled = model(torch.zeros(4, ckpt["in_dim"])).numpy()
    out_phys = scaled_to_physical_targets(out_scaled, bundle["y_scaler"])
    assert out_phys.shape == (4, 3)
    assert np.all(np.isfinite(out_phys))
    assert np.all(out_phys[:, 1] > 0.0)
