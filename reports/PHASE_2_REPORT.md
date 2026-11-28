# Phase 2 Report: Leak-Free Splits, Geometry Parameterization & Tabular Baselines

**Project:** Machine Learning-Based 2D Airfoil Aerodynamic Surrogate Modelling  
**Date:** 2026-11-27  
**Status:** Phase 2 Complete (`test` set strictly untouched; awaiting Phase 3 approval)

---

## 1. Compact Feature Store & Leak-Free Clustered Splits

Implemented in [build_feature_store.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/data/build_feature_store.py) and [split.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/data/split.py):

- **Compact Processed Storage:**
  - `data/processed/airfoil_geometries.npz` (`1.26 MB`, `825` airfoils, `818` active with polars)
  - `data/processed/polars_core.parquet` (`6.21 MB`, `765,263` rows across the core 10-cell grid $Re \in \{5\times 10^4, 10^5, 2\times 10^5, 5\times 10^5, 10^6\} \times N_{\text{crit}} \in \{5, 9\}$)
  - `data/processed/polars_ood_flow.parquet` (`69.7 KB`, `3,279` sparse edge rows across `14` airfoils at $N_{\text{crit}} \in \{0, 1\}$ or $Re \in \{2.31\times 10^5, 2\times 10^6, 5\times 10^6\}$)
- **Near-Duplicate Clustering:** Connected components at $\text{RMS }\Delta(y/c) < 10^{-3}$ grouped the `818` active airfoils into **`807` distinct geometry clusters**, keeping all `11` near-duplicate airfoil pairs co-located in the same partition.
- **Stratified Grouped Split (`random_seed = 42`):**

| Partition | Airfoils | Clusters | Core Polar Rows | OOD Flow Rows | Mean $t/c$ | Mean Camber | Role |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`train`** | `571` | `563` | `534,339` | `3,230` | `12.40%` | `3.39%` | Model & scaler/PCA fitting only |
| **`val`** | `123` | `122` | `114,207` | `49` | `12.33%` | `3.40%` | Representation ablation & model selection |
| **`test`** | `124` | `122` | `116,717` | `0` | `12.11%` | `3.17%` | **Reserved & untouched** for final evaluation |

`zero_leakage_verified = True` across all partitions ([split_summary.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/split_summary.json)).

---

## 2. Geometry Parameterization & Train-Only Feature Engineering

Implemented in [parameterize.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/geometry/parameterize.py) and [build_features.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/features/build_features.py) ([geometry_parameterization_summary.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/geometry_parameterization_summary.json)):

- **Kulfan CST (Order 7):** `16` Bernstein weights (`8` upper + `8` lower) + `2` TE ordinates (`y_te_upper`, `y_te_lower`) across all `818` airfoils achieved:
  - **Median reconstruction RMSE:** `2.09e-4` chord (`0.021%`)
  - **Mean reconstruction RMSE:** `3.69e-4` chord (`p95 = 1.41e-3`, `max = 6.69e-3`)
- **Physical Descriptors (`14` features):** `max_thickness_c`, `x_max_thickness_c`, `max_camber_c`, `x_max_camber_c`, thickness & camber at `25%`, `50%`, `75%` chord, estimated LE radius `le_radius_est`, `te_gap`, `te_wedge_angle_deg`, and cross-sectional `area_c2`.
- **Train-Only PCA (`16` modes):** `StandardScaler` + `PCA(n_components=16)` fitted exclusively on the `571` training airfoils explained **`99.957%`** of standardized coordinate variance.
- **Flow Features (`3` features):** `alpha`, `log10_Re`, `Ncrit`.

---

## 3. Unseen-Airfoil Validation Results (`123` Airfoils, `114,207` Rows)

All experiments were trained on `train` (`534,339` rows) and evaluated strictly on unseen validation airfoils (`val`) via [baselines.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/models/baselines.py) ([phase2_validation_results.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/phase2_validation_results.json)):

| Model | Representation | Features | $C_D$ Transform | Train (s) | $C_L$ RMSE ($R^2$) | $C_D$ MAE (Counts) | $C_D$ MedAE (Counts) | $C_D$ MAPE | $C_D$ RMSE ($R^2$) | $C_m$ RMSE ($R^2$) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ridge** | `descriptors` | 17 | `linear` | 0.12 | 0.2106 (0.9204) | 202.40 | 167.81 | 80.87% | 0.0267 (0.2148) | 0.0270 (0.7163) |
| **Ridge** | `pca_descriptors` | 33 | `linear` | 0.21 | 0.2077 (0.9225) | 201.19 | 165.72 | 80.55% | 0.0267 (0.2190) | 0.0256 (0.7445) |
| **Ridge** | `cst_descriptors` | 35 | `linear` | 2.31 | 0.2077 (0.9225) | 202.31 | 168.34 | 81.55% | 0.0267 (0.2179) | 0.0256 (0.7440) |
| **RandomForest** | `cst_descriptors` | 35 | `log10` | 172.68 | 0.1095 (0.9785) | 50.97 | 19.89 | 13.26% | 0.0102 (0.8863) | 0.0186 (0.8645) |
| **XGBoost** | `descriptors` | 17 | `log10` | 13.88 | 0.1040 (0.9806) | 58.03 | 22.80 | 15.17% | 0.0116 (0.8516) | 0.0166 (0.8928) |
| **XGBoost** | `cst_descriptors` | 35 | `linear` | 27.39 | 0.0945 (0.9840) | 51.80 | 22.77 | 14.82% | **0.0097 (0.8963)** | 0.0156 (0.9054) |
| **XGBoost** | `cst_descriptors` | 35 | `log10` | 23.26 | 0.0945 (0.9840) | **50.42** | **18.92** | **12.67%** | 0.0107 (0.8734) | 0.0156 (0.9054) |
| **XGBoost** | `pca_descriptors` | 33 | `log10` | 23.86 | **0.0911 (0.9851)** | 51.99 | 19.89 | 13.07% | 0.0107 (0.8736) | **0.0147 (0.9159)** |

---

## 4. Key Scientific ML Findings from Phase 2

1. **Nonlinearity is Essential for Aerodynamics:** Ridge regression fails on drag ($R^2 \approx 0.22$, `202` drag counts MAE, and `44` unphysical negative $C_D$ predictions on `cst_descriptors`), whereas XGBoost improves $C_L$ RMSE by **`2.3x`**, $C_D$ MAE by **`4.0x`**, and $C_m$ RMSE by **`1.7x`**.
2. **Shape Parameterization Improves Significantly Over Descriptors Alone:** Adding either CST weights or train-fitted PCA modes to descriptors lowers $C_L$ RMSE (`0.1040` $\to$ `0.0911–0.0945`), $C_D$ MAE (`58.0` $\to$ `50.4–52.0` counts), and $C_m$ RMSE (`0.0166` $\to$ `0.0147–0.0156`).
3. **CST vs. PCA Trade-off:** `cst_descriptors` achieved the **best drag accuracy** (`50.42` counts MAE, `18.92` counts MedAE, `12.67%` MAPE) and is analytically independent of training dataset statistics, while `pca_descriptors` edged ahead on $C_L$ (`0.0911` RMSE) and $C_m$ (`0.0147` RMSE). Combining CST + descriptors (and testing concatenated CST + PCA + descriptors or direct cosine-station coordinates with neural networks) is a strong candidate for Phase 3.
4. **$\log_{10}(C_D)$ vs. Linear $C_D$ Trade-off:** Training on $\log_{10}(C_D)$ guaranteed `0` non-positive drag predictions and reduced median drag error by **`16.9%`** (`22.77` $\to$ `18.92` counts) and MAPE by **`14.5%`** (`14.82%` $\to$ `12.67%`). However, exponentiating errors in the high-drag stall tail raised `Cd` RMSE slightly (`0.0097` $\to$ `0.0107`).
5. **Compute Efficiency:** On 8 Apple M1 CPU cores, XGBoost (`hist`) trained `~7.4x` faster (`23.3s`) than Random Forest (`172.7s`) with better $C_L$ and $C_m$ accuracy.

---

## 5. Diagnostic Visualizations Generated

- [cst_reconstruction_examples.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/cst_reconstruction_examples.png)
- [split_distributions.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/split_distributions.png)
- [phase2_validation_comparison.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase2_validation_comparison.png)
- [phase2_validation_parity.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase2_validation_parity.png)
- [phase2_unseen_polar_curves.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase2_unseen_polar_curves.png)

---

## 6. Recommended Phase 3 Plan (Neural Surrogates & Final Evaluation)

1. **PyTorch Multi-Output Surrogate Architectures:** Build modular PyTorch MLPs / ResNet-MLPs (plus optional 1D-Conv encoder over the 100-point geometry coordinates vs. hybrid CST+PCA+descriptors) predicting $[C_L, \log_{10}(C_D), C_m]$ jointly.
2. **CPU vs. Apple M1 MPS Benchmark:** Empirically measure epoch throughput and memory footprint on CPU vs. `torch.device("mps")` before full training.
3. **Physics-Aware Loss & Hyperparameter Tuning (on `val` only):** Test Huber/Smooth-L1 loss on $\log_{10}(C_D)$ or hybrid weighted MSE to balance cruise drag counts against deep-stall outliers, plus learning-rate scheduling and dropout/weight decay.
4. **Final Held-Out Unseen-Airfoil Evaluation (`test`):** After locking the winning model on `val`, evaluate **once** on the `124` unseen test airfoils (`116,717` rows) plus the `polars_ood_flow.parquet` out-of-distribution regime probe, and package the best model for Phase 4 Streamlit inference.
