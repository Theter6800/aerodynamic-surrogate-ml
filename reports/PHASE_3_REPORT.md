# Phase 3 Report: Deep Learning Surrogates, Hardware Benchmarking & Final Held-Out Evaluation

**Project:** Machine Learning-Based 2D Airfoil Aerodynamic Surrogate Modelling  
**Date:** 2026-11-27  
**Status:** Phase 3 Complete (Single-shot held-out evaluation completed; awaiting Phase 4 approval for Streamlit deployment)

---

## 1. Empirical Hardware Benchmark (CPU vs. Apple M1 MPS)

Measured with `batch_size = 2048` on `534,339` training rows for `ResNetMLP` (`in_dim=51`, `hidden_dim=256`, `4` residual blocks) ([phase3_validation_results.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/phase3_validation_results.json)):

| Backend | Epoch Times (s) | Mean Epoch Time (s) | Throughput (samples/s) | Selected |
| :--- | :--- | ---: | ---: | :---: |
| **CPU (8 M1 cores)** | `[13.56, 13.34, 12.06]` | `12.99` | `41,141.1` | — |
| **Apple M1 MPS GPU** | `[5.81, 6.37, 5.37]` | **`5.85`** | **`91,367.3`** | **Yes (`2.22x` faster)** |

---

## 2. Unseen-Airfoil Validation Comparison (`123` Airfoils, `114,207` Rows)

All Phase 3 architectures, loss functions, and ensemble blends were tuned and compared strictly on `val`:

| Model | Features | Loss / Transform | Best Epoch | Train (s) | $C_L$ RMSE ($R^2$) | $C_D$ MAE (Counts) | $C_D$ MedAE (Counts) | $C_D$ MAPE | $C_D$ RMSE ($R^2$) | $C_m$ RMSE ($R^2$) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase 2 XGBoost (`pca_desc`)** | 33 | $\log_{10} C_D$ | — | 23.86 | 0.0911 (0.9851) | 51.99 | 19.89 | 13.07% | 0.0107 (0.8736) | 0.0147 (0.9159) |
| **Phase 3 XGBoost Hybrid Tuned** | 51 | $\log_{10} C_D$ | — | 75.68 | 0.0878 (0.9862) | 46.47 | 16.84 | 11.43% | 0.0100 (0.8893) | 0.0145 (0.9175) |
| **AirfoilConv1D_Huber** | `2x100` + 17 | SmoothL1(0.5) | 13 | 844.82 | 0.0719 (0.9907) | 40.48 | 15.05 | 10.94% | 0.0083 (0.9235) | 0.0116 (0.9473) |
| **ResNetMLP_CST_Huber** | 35 | SmoothL1(0.5) | 23 | 236.32 | 0.0585 (0.9939) | 31.48 | 10.62 | 8.17% | 0.0068 (0.9492) | **0.0084 (0.9723)** |
| **ResNetMLP_Hybrid_MSE** | 51 | MSE | 22 | 233.68 | 0.0579 (0.9940) | 29.80 | **9.98** | 7.62% | 0.0066 (0.9525) | 0.0091 (0.9678) |
| **Ensemble (0.7 MLP + 0.3 XGB)** | 51 | Blend | — | 331.61 | 0.0574 (0.9941) | 30.52 | 10.67 | 7.66% | 0.0065 (0.9538) | 0.0094 (0.9656) |
| **ResNetMLP_Hybrid_Huber** | **51** | **SmoothL1(0.5)** | **23** | **255.93** | **0.0562 (0.9943)** | **29.43** | 10.20 | **7.57%** | **0.0064 (0.9547)** | 0.0092 (0.9672) |

**Model Selection Decision (Locked on `val`):** **`ResNetMLP_Hybrid_Huber`** achieved the best validation $C_L$ RMSE (`0.0562`), $C_D$ MAE (`29.43` counts), $C_D$ MAPE (`7.57%`), and $C_D$ RMSE (`0.0064`), outperforming both tuned XGBoost and the 1D-CNN coordinate network.

---

## 3. Final Held-Out Unseen-Airfoil Test Results (`124` Airfoils, `116,717` Rows)

Evaluated **once** via [final_eval.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/evaluation/final_eval.py) ([phase3_final_test_results.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/phase3_final_test_results.json)):

### 3.1 Overall Held-Out Test Performance

| Model | $C_L$ MAE | $C_L$ RMSE ($R^2$) | $C_D$ MAE (Counts) | $C_D$ MedAE (Counts) | $C_D$ MAPE | $C_D$ RMSE ($R^2$) | $C_m$ MAE | $C_m$ RMSE ($R^2$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase 2 Best Baseline** | 0.0574 | 0.0936 (0.9843) | 48.48 | 19.60 | 13.28% | 0.0094 (0.8967) | 0.0102 | 0.0169 (0.8853) |
| **XGBoost Hybrid Tuned** | 0.0525 | 0.0866 (0.9865) | 41.93 | 16.58 | 11.46% | 0.0082 (0.9217) | 0.0094 | 0.0154 (0.9049) |
| **AirfoilConv1D_Huber** | 0.0465 | 0.0775 (0.9892) | 40.43 | 14.79 | 11.48% | 0.0081 (0.9235) | 0.0073 | 0.0131 (0.9316) |
| **ResNetMLP_Hybrid_Huber (Winner)** | **0.0318** | **0.0556 (0.9944)** | **28.00** | **9.30** | **7.58%** | **0.0065 (0.9503)** | **0.0044** | **0.0073 (0.9786)** |

- **Zero non-positive drag predictions:** `0 / 116,717` rows.
- **Measured Inference Latency (Apple M1 MPS):** `18.39 ms` for `10,000` simultaneous queries (`~543,774` queries/sec) for `ResNetMLP_Hybrid_Huber`.

### 3.2 Winner Regime Breakdown on Held-Out `test`

| Regime Slice | Rows | $C_L$ MAE / RMSE | $C_D$ MAE / MedAE (Counts) | $C_D$ MAPE | $C_m$ MAE / RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Attached / Cruise (`\|alpha\| <= 8°`)** | `72,056` | `0.0253` / `0.0450` | **`16.04`** / **`5.66`** | **`6.37%`** | `0.0040` / `0.0069` |
| **High-$\alpha$ / Stall (`\|alpha\| > 8°`)** | `44,661` | `0.0422` / `0.0694` | `47.30` / `21.96` | `9.53%` | `0.0052` / `0.0080` |
| **Thin Airfoils (`t/c < 10%`)** | `34,725` | `0.0215` / `0.0384` | `22.77` / `6.88` | `7.06%` | `0.0030` / `0.0054` |
| **Medium Airfoils (`10% <= t/c <= 16%`)** | `58,597` | `0.0309` / `0.0522` | `27.01` / `9.33` | `7.48%` | `0.0046` / `0.0074` |
| **Thick Airfoils (`t/c > 16%`)** | `23,395` | `0.0492` / `0.0801` | `38.24` / `14.18` | `8.59%` | `0.0062` / `0.0094` |
| **$Re = 200,000$ (lowest error $Re$)** | `23,219` | `0.0287` / `0.0521` | `25.14` / `8.62` | `6.64%` | `0.0041` / `0.0066` |
| **$Re = 50,000$ (low-$Re$ viscous)** | `20,262` | `0.0337` / `0.0579` | `31.33` / `12.98` | `5.06%` | `0.0047` / `0.0080` |

### 3.3 Out-of-Distribution Flow Probe (`polars_ood_flow.parquet`)
On the `49` unseen validation-airfoil rows at out-of-core $(Re, N_{\text{crit}})$ regimes (`Ncrit` $\in \{0, 1\}$ or $Re \ge 2\times 10^6$), `ResNetMLP_Hybrid_Huber` achieved $C_L$ MAE `0.0595` ($R^2 = 0.9645$), $C_D$ MAE `39.45` counts (`38.48%` MAPE), and $C_m$ MAE `0.0046`—confirming graceful lift generalization while flagging higher relative drag uncertainty outside the dense $Re \in [5\times 10^4, 10^6], N_{\text{crit}} \in \{5, 9\}$ training domain.

---

## 4. Visualizations & Automated Tests

- [phase3_device_benchmark_and_loss.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase3_device_benchmark_and_loss.png)
- [phase3_val_model_comparison.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase3_val_model_comparison.png)
- [phase3_test_parity_and_residuals.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase3_test_parity_and_residuals.png)
- [phase3_test_unseen_polars.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/phase3_test_unseen_polars.png)
- **Full Pytest Suite:** **`18 passed in 4.49s`** ([test_phase1.py](file:///Users/anirudh/aerodynamic-surrogate-ml/tests/test_phase1.py), [test_phase2.py](file:///Users/anirudh/aerodynamic-surrogate-ml/tests/test_phase2.py), [test_phase3.py](file:///Users/anirudh/aerodynamic-surrogate-ml/tests/test_phase3.py)).

---

## 5. Recommended Phase 4 Plan (Interactive Streamlit Surrogate App & Portfolio Polish)

1. Build a reusable inference module (`src/models/predict.py`) loading the locked `ResNetMLP_Hybrid_Huber` checkpoint + train-fitted scalers/PCA to evaluate either dataset airfoils, NACA 4-digit custom airfoils, or uploaded `.dat`/`.txt` airfoil coordinate files across custom $(\alpha, Re, N_{\text{crit}})$ sweeps.
2. Implement the interactive **Streamlit** application ([app.py](file:///Users/anirudh/aerodynamic-surrogate-ml/app.py)) visualizing airfoil geometry, predicted $C_L(\alpha)$, $C_D(\alpha)$, $C_m(\alpha)$, Drag Polar, $L/D$, and model benchmark diagnostics with explicit XFOIL/domain validity warnings.
3. Add end-to-end inference & UI-helper tests (`tests/test_phase4.py`) and polish `README.md` for GitHub placement showcase.
