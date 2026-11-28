# Project Progress Log

## Phase Status Overview

| Phase | Scope | Status | Completion Date |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Environment setup, dataset acquisition, inspection, geometry validation, EDA visualizations, feasibility assessment, automated tests, and documentation | **Completed** | 2026-11-27 |
| **Phase 2** | Leak-free grouped/near-duplicate-aware dataset splitting, feature engineering (`CST` + descriptors + train-only PCA + flow transforms), and tabular baseline models (Ridge, Random Forest, XGBoost) | **Completed** | 2026-11-27 |
| **Phase 3** | Deep learning surrogates (PyTorch MLP/ResNet, 1D-CNN, CPU vs MPS benchmark), hyperparameter/loss tuning on `val`, and single final evaluation on held-out `test` | **Completed** | 2026-11-27 |
| **Phase 4** | Streamlit interactive surrogate app, custom airfoil inference module, end-to-end tests, and final portfolio polish | **Completed** | 2026-11-28 |

---

## Phase 1 Milestone Checklist

- [x] **Task 1 (Environment Setup):** Inspected macOS arm64 (Apple M1, 8 cores, 8 GB RAM, Metal MPS available), created `.venv` (Python 3.9.6), installed dependencies, recorded versions in [reports/metrics/environment_info.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/environment_info.json) and [docs/installed_packages_freeze.txt](file:///Users/anirudh/aerodynamic-surrogate-ml/docs/installed_packages_freeze.txt), created project directory structure and `.gitignore`.
- [x] **Task 2 (Dataset Acquisition):** Verified NASA repo documentation and S3 archive size, ran resumable download (`1,569,105,133` bytes), verified SHA-256 checksum, safely extracted `825` JSON files (`5.994 GB` uncompressed), preserved raw archive, documented provenance in [docs/DATASET_PROVENANCE.md](file:///Users/anirudh/aerodynamic-surrogate-ml/docs/DATASET_PROVENANCE.md).
- [x] **Task 3 (Dataset Inspection):** Implemented [src/data/inspect_dataset.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/data/inspect_dataset.py); observed `825` unique airfoils (`818` with polars, `7` with zero polars), `768,542` polar records, confirmed `Mach` absent and `Cp_ss`/`Cp_ps` present.
- [x] **Task 4 (Geometry Validation):** Implemented [src/geometry/validate.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/geometry/validate.py); detected `1` surface-crossing geometry (`ua79sfm-il`), `0` exact duplicates, and `11` near-duplicate airfoil pairs (`rms_y_diff < 1e-3`); plotted 16 representative airfoils and descriptor distributions.
- [x] **Task 5 (Aerodynamic Data Visualization):** Implemented [src/visualization/phase1_plots.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/visualization/phase1_plots.py); generated separate `Re` and `Ncrit` polar comparisons, global distributions, and anomaly diagnostics.
- [x] **Task 6 (Feasibility Assessment):** Evaluated 4 geometry representations and hardware budget; documented recommendations in [reports/PHASE_1_REPORT.md](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/PHASE_1_REPORT.md).
- [x] **Task 7 (Testing):** Implemented and executed [tests/test_phase1.py](file:///Users/anirudh/aerodynamic-surrogate-ml/tests/test_phase1.py) (`7 passed`).
- [x] **Task 8 (Documentation):** Created `README.md`, `DATA_DICTIONARY.md`, `DATASET_PROVENANCE.md`, `PROJECT_PROGRESS.md`, `PHASE_1_LEARNING_GUIDE.md`, `DATA_QUALITY_REPORT.md`, and `PHASE_1_REPORT.md`.

---

## Phase 2 Milestone Checklist

- [x] **Compact Feature Store:** Packed `airfoil_geometries.npz` (`1.26 MB`), `polars_core.parquet` (`6.21 MB`, `765,263` rows), and `polars_ood_flow.parquet` (`3,279` rows).
- [x] **Leak-Free Clustered Splitting:** Clustered `818` active airfoils into `807` connected components (`rms_y_diff < 1e-3`) and assigned `train` (`571`), `val` (`123`), `test` (`124`) with zero leakage verified.
- [x] **Geometry Parameterization:** Implemented order-7 Kulfan CST (`median RMSE = 2.09e-4`), `14` physical descriptors, and train-only `16`-mode PCA (`99.957%` variance explained).
- [x] **Tabular Baselines & Ablations (`val` only):** Compared Ridge, Random Forest, and XGBoost across `descriptors`, `pca_descriptors`, `cst_descriptors`, and `linear` vs `log10(Cd)`; `test` remains untouched.
- [x] **Visualizations & Automated Tests:** Generated 5 Phase 2 diagnostic plots and passed all `14` tests (`test_phase1.py` + `test_phase2.py`).
- [x] **Documentation:** Created [PHASE_2_REPORT.md](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/PHASE_2_REPORT.md) and [PHASE_2_LEARNING_GUIDE.md](file:///Users/anirudh/aerodynamic-surrogate-ml/docs/PHASE_2_LEARNING_GUIDE.md).

---

## Phase 3 Milestone Checklist

- [x] **CPU vs. MPS Benchmark:** Measured Apple M1 MPS at `5.85 s/epoch` (`91,367` samples/s), `2.22x` faster than CPU (`12.99 s/epoch`).
- [x] **Independent PyTorch Architectures:** Built `ResNetMLP` and dual-branch `AirfoilConvSurrogate` in [neural_surrogate.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/models/neural_surrogate.py).
- [x] **Validation Tuning & Selection:** Selected `ResNetMLP_Hybrid_Huber` (`val` $C_L$ RMSE `0.0562`, $C_D$ MAE `29.43` counts, $C_m$ RMSE `0.0092`) over MSE ablation, 1D-CNN, tuned XGBoost, and ensembles.
- [x] **Single Final Held-Out Test Evaluation:** Evaluated once on `124` unseen test airfoils (`116,717` rows): $C_L$ $R^2 = 0.9944$ (`0.0556` RMSE), $C_D$ $R^2 = 0.9503$ (`28.00` counts MAE, `9.30` counts MedAE, `7.58%` MAPE), $C_m$ $R^2 = 0.9786$ (`0.0073` RMSE).
- [x] **Visualizations & Automated Tests:** Generated 4 Phase 3 plots and passed all `18` tests (`test_phase1.py` + `test_phase2.py` + `test_phase3.py`).
- [x] **Documentation:** Created [PHASE_3_REPORT.md](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/PHASE_3_REPORT.md) and [PHASE_3_LEARNING_GUIDE.md](file:///Users/anirudh/aerodynamic-surrogate-ml/docs/PHASE_3_LEARNING_GUIDE.md).

---

## Phase 4 Milestone Checklist

- [x] **Surrogate Inference Engine:** Implemented [predict.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/models/predict.py) supporting unseen dataset lookup, parametric NACA 4-digit generation, and Selig/Lednicer `.dat` upload parsing with domain-validity checks.
- [x] **Interactive Streamlit App:** Implemented 3-tab dashboard in [app.py](file:///Users/anirudh/aerodynamic-surrogate-ml/app.py) (Polar Explorer, Side-by-Side Comparison, Benchmark Diagnostics) and verified via `streamlit.testing.v1.AppTest`.
- [x] **End-to-End Tests & Portfolio Polish:** Created [test_phase4.py](file:///Users/anirudh/aerodynamic-surrogate-ml/tests/test_phase4.py), updated [README.md](file:///Users/anirudh/aerodynamic-surrogate-ml/README.md), and wrote [PHASE_4_REPORT.md](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/PHASE_4_REPORT.md).

---

## Critical ML Governance Rules (Active for Phase 2+)

1. **No row-level random splitting:** Always split by airfoil cluster ID so all $(\alpha, Re, N_{\text{crit}})$ points for an airfoil—and any near-duplicate variants (`rms_y_diff < 1e-3`)—stay in the same partition.
2. **Train-only preprocessing:** Fit scalers, CST/PCA projections, and outlier filters exclusively on the training partition.
3. **Model selection discipline:** Compare representations and hyperparameters strictly on validation folds; evaluate the held-out unseen-airfoil test set once at final evaluation.
4. **Honest fidelity framing:** Report all metrics as XFOIL surrogate accuracy, never experimental or RANS CFD accuracy.
