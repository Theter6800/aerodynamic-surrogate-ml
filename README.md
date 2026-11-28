# 2D Airfoil Aerodynamic Surrogate Modelling (Scientific ML)

An independent, reproducible, end-to-end scientific machine learning surrogate predicting 2D airfoil aerodynamic coefficients ($C_L$, $C_D$, $C_m$) from airfoil geometry and flow conditions ($\alpha$, $Re$, $N_{\text{crit}}$) using XFOIL-labeled data from the official **NASA Airfoil Learning** dataset.

> **Project Status:** **Complete (Phases 1–4)** — End-to-end data pipeline, leak-free clustered evaluation, PyTorch `ResNetMLP` surrogate, single-shot held-out unseen-airfoil benchmark, interactive Streamlit app, and `23` automated tests.

---

## Highlights & Key Results

- **Honest Physical Provenance:** Labels come from NASA's XFOIL runs (`Mach = 0`, 2D coupled panel + integral boundary-layer solver), **not** wind-tunnel experiments or RANS CFD.
- **Zero Geometry Leakage:** `818` active airfoils (`765,263` core rows across $Re \in [5\times 10^4, 10^6], N_{\text{crit}} \in \{5, 9\}$) were clustered by connected components ($\text{RMS }\Delta y/c < 10^{-3}$) into `807` clusters so all `11` near-duplicate geometry pairs stay in the same split (`571` train / `123` val / `124` held-out unseen test). All scalers and PCA modes were fitted strictly on `train`.
- **Physics-Informed Hybrid Representation (`51` features):** Order-7 Kulfan **CST** parameters (`18`, median reconstruction RMSE `2.09e-4`) + train-fitted **PCA** (`16` modes, `99.96%` variance) + `14` geometric descriptors + flow features (`alpha`, `log10_Re`, `Ncrit`).
- **Held-Out Unseen-Airfoil Test Benchmark (`124` Airfoils, `116,717` Rows):**

| Model | $C_L$ RMSE ($R^2$) | $C_D$ MAE (Counts) | $C_D$ MedAE (Counts) | $C_D$ MAPE | $C_D$ RMSE ($R^2$) | $C_m$ RMSE ($R^2$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase 2 XGBoost (`pca_desc`)** | 0.0936 (0.9843) | 48.48 | 19.60 | 13.28% | 0.0094 (0.8967) | 0.0169 (0.8853) |
| **Phase 3 XGBoost Hybrid Tuned** | 0.0866 (0.9865) | 41.93 | 16.58 | 11.46% | 0.0082 (0.9217) | 0.0154 (0.9049) |
| **Phase 3 AirfoilConv1D (Huber)** | 0.0775 (0.9892) | 40.43 | 14.79 | 11.48% | 0.0081 (0.9235) | 0.0131 (0.9316) |
| **Phase 3 `ResNetMLP_Hybrid_Huber`** | **0.0556 (0.9944)** | **28.00** | **9.30** | **7.58%** | **0.0065 (0.9503)** | **0.0073 (0.9786)** |

- **Cruise / Attached Regime (`|alpha| <= 8°`, `72,056` test rows):** $C_L$ MAE `0.0253`, $C_D$ MedAE **`5.66` drag counts** (`6.37%` MAPE), $C_m$ MAE `0.00396`.
- **Empirical Throughput:** `18.39 ms` for `10,000` queries on Apple M1 MPS (`~543.8k` queries/sec; `2.22x` faster training than CPU).

---

## Repository Structure

```text
aerodynamic-surrogate-ml/
├── configs/                # Phase 1, 2, 3 YAML configurations
├── data/
│   ├── raw/                # Preserved NASA zip + extracted JSONs (gitignored)
│   ├── interim/            # Phase 1 inspection & validation CSVs (gitignored)
│   └── processed/          # Compact NPZ/Parquet stores & splits (gitignored)
├── docs/                   # Data dictionary, provenance, progress & learning guides
├── models/                 # Saved scalers & PyTorch/XGBoost checkpoints (gitignored)
├── reports/
│   ├── figures/            # Geometry, polar, ablation, and test parity plots
│   ├── metrics/            # Machine-readable JSON benchmark records
│   └── PHASE_{1..4}_REPORT.md, DATA_QUALITY_REPORT.md
├── src/
│   ├── data/               # acquire.py, inspect_dataset.py, build_feature_store.py, split.py
│   ├── geometry/           # validate.py, parameterize.py
│   ├── features/           # build_features.py
│   ├── models/             # baselines.py, neural_surrogate.py, train_nn.py, predict.py
│   ├── evaluation/         # metrics.py, final_eval.py
│   └── visualization/      # phase1_plots.py, phase2_plots.py, phase3_plots.py
├── tests/                  # Pytest suite (test_phase1..4.py)
├── app.py                  # Interactive Streamlit surrogate dashboard
├── requirements.txt
└── .gitignore
```

---

## Quickstart & Reproducibility

```bash
# 1. Environment setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Launch interactive Streamlit surrogate app (uses trained Phase 3 checkpoint)
streamlit run app.py

# 3. Run full automated test suite (23 tests across Phases 1–4)
pytest -v
```

To reproduce the entire pipeline from raw download through final evaluation:

```bash
python -m src.data.acquire
python -m src.data.inspect_dataset
python -m src.geometry.validate
python -m src.data.build_feature_store
python -m src.data.split
python -m src.features.build_features
python -m src.models.baselines
python -m src.models.train_nn
python -m src.evaluation.final_eval
```

---

## Documentation Index

- [Phase 1 Report](reports/PHASE_1_REPORT.md) | [Data Quality Report](reports/DATA_QUALITY_REPORT.md) | [Data Dictionary](docs/DATA_DICTIONARY.md) | [Provenance](docs/DATASET_PROVENANCE.md)
- [Phase 2 Report](reports/PHASE_2_REPORT.md) | [Phase 2 Learning Guide](docs/PHASE_2_LEARNING_GUIDE.md)
- [Phase 3 Report](reports/PHASE_3_REPORT.md) | [Phase 3 Learning Guide](docs/PHASE_3_LEARNING_GUIDE.md)
- [Phase 4 Report](reports/PHASE_4_REPORT.md) | [Project Progress Log](docs/PROJECT_PROGRESS.md)
