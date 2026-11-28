# Phase 1 Report: Dataset Acquisition, Validation & Feasibility Assessment

**Project:** Machine Learning-Based 2D Airfoil Aerodynamic Surrogate Modelling  
**Author:** Anirudh (M.Tech Space, Planetary & Astronomical Sciences and Engineering, IIT Kanpur)  
**Date:** 2026-11-27  
**Status:** Phase 1 Complete (No ML models trained; awaiting Phase 2 approval)

---

## 1. Hardware & Software Environment

Measured directly on the target workstation ([environment_info.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/environment_info.json)):
- **OS & Architecture:** macOS 26.7.3 (`arm64`)
- **CPU:** Apple M1, 8 cores
- **Memory (RAM):** 8 GB (`8,589,934,592` bytes)
- **GPU:** Apple M1 7-core GPU (Metal 4); PyTorch `2.8.0` reports **`mps_available = True`**, `cuda_available = False`
- **Python:** `3.9.6` inside local `.venv`
- **Key Installed Libraries:** `numpy 2.0.2`, `pandas 2.3.3`, `scipy 1.13.1`, `matplotlib 3.9.4`, `seaborn 0.13.2`, `scikit-learn 1.6.1`, `xgboost 2.1.4`, `torch 2.8.0`, `joblib 1.5.3`, `streamlit 1.50.0`, `pytest 8.4.2`
- **Disk Constraint Note:** After acquiring and extracting the dataset (`~7.56 GB` combined archive + JSONs) and installing `.venv`, approximately `~2.1 GB` free disk space remains. Phase 2 should store processed tabular datasets in compact binary format (Parquet/NPZ, skipping `Cp` vectors for scalar-target training) so disk usage remains lightweight.

---

## 2. Dataset Overview & Verified Schema

- **Archive:** `airfoil-learning-dataset.zip` (`1,569,105,133` bytes = `1.569 GB`), SHA-256 `6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39`
- **Extracted Structure:** `json/` subdirectory containing `825` `.json` files (`5,993,899,498` uncompressed bytes = `5.994 GB`)
- **Airfoils:** `825` unique airfoils (`818` with polar data, `7` with `0` polars)
- **Aerodynamic Records:** `768,542` XFOIL evaluations
- **Inputs Available:**
  - Geometry: `xss`, `yss`, `xps`, `yps` (all `825` airfoils uniformly discretized to `100` upper and `100` lower stations on $x/c \in [0, 1]$)
  - Flow conditions: `alpha` ($[-19.75^\circ, +24.25^\circ]$), `Re` ($5\times 10^4$ to $5\times 10^6$, 8 unique values), `Ncrit` ($\{0, 1, 5, 9\}$)
  - **Mach number (`Mach`):** Verified **absent** (XFOIL runs used `Mach=0`).
- **Targets Available:**
  - Primary scalar targets: `Cl` ($[-2.2899, 2.5113]$), `Cd` ($[0.00265, 0.59188]$), `Cm` ($[-0.5010, 0.2780]$)
  - Auxiliary / future targets: `Cdp` ($[-0.00108, 0.59038]$), `Cp_ss` (len=100), `Cp_ps` (len=100)

---

## 3. Geometry & Aerodynamic Exploratory Findings

1. **Pre-standardized Coordinate Grids:** All 825 airfoils are already chord-normalized ($x \in [0, 1]$), strictly ordered from leading edge to trailing edge on both surfaces, with `100` points per surface and `0` duplicate points.
2. **Diversity of Airfoil Families:** Thickness spans $2.0\%$ (`sc20402-il`) to $66.4\%$ (`fx79w660a-il`, median $11.95\%$); camber spans $-4.51\%$ to $+16.03\%$ (median $3.20\%$); blunt trailing edges exist up to `te_gap` $= 23.39\%$ (`ah93w480b-il`).
3. **Critical Leakage Finding (Near-Duplicates):** `11` pairs of airfoils have $\text{RMS }\Delta(y/c) < 10^{-3}$, down to $1.15 \times 10^{-5}$ (`a63a108c-il` vs `ames02-il`). Grouped splitting MUST cluster these pairs together.
4. **Physical Trends Verified:** Plots across `Re` and `Ncrit` ([aerodynamic_polars_by_re.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/aerodynamic_polars_by_re.png), [aerodynamic_polars_by_ncrit.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/aerodynamic_polars_by_ncrit.png)) recover classical aerodynamic behavior—higher $Re$ increases $C_{L,\max}$, delays stall, lowers $C_{D,\min}$, and raises $(L/D)_{\max}$; higher $N_{\text{crit}}$ delays laminar-to-turbulent transition, modifying laminar drag buckets and low-$Re$ separation bubbles.
5. **Solver Artifacts Observed:** Rare single-point XFOIL spikes (`e332-il`, `goe10k-il`) and 2 negative `Cdp` points (`fx61163-il`) are documented in [DATA_QUALITY_REPORT.md](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/DATA_QUALITY_REPORT.md).

---

## 4. Feasibility Assessment: Geometry Representation Trade-offs

| Representation | Dimensionality | Advantages | Limitations | Implementation Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **A. Geometric Descriptors** (`max_t/c`, `x_t`, `max_camber`, `x_camber`, `LE_radius`, `TE_gap`, `TE_angle`, area) | Low ($\sim 8\text{--}12$) | Physically interpretable; ideal for tree models (XGBoost/RF) and aerodynamic sanity checks; zero leakage if computed per airfoil. | Lossy: two airfoils with different reflex, nose droop, or S-shaped camber can share identical scalar summaries. | **Low** (straightforward numpy/scipy formulas on `xss, yss, xps, yps`). |
| **B. Fixed-Length Resampled Coordinates** (cosine-clustered $y_{\text{ss}}, y_{\text{ps}}$ at $m$ stations) | High ($\sim 60\text{--}200$) | Exact geometric fidelity up to grid resolution; no parameterization fitting error (handles blunt TEs and reflex shapes directly). | High collinearity between adjacent stations; bloated feature space for tree models; sensitive to local noise. | **Low** (already on 100-point grid; cosine resampling via PCHIP takes a few lines). |
| **C. Class Shape Transformation (CST)** (Kulfan Bernstein polynomials + TE thickness) | Compact ($\sim 12\text{--}22$) | Smooth, analytical, aerospace-standard parameterization; captures LE radius & aft camber cleanly; low collinearity; works well for **both** XGBoost and MLPs. | Needs careful least-squares weighting near LE ($x^{0.5}$) and explicit TE thickness term $\Delta y_{\text{TE}}$ for blunt-TE airfoils (`te_gap > 0`). | **Medium** (linear least-squares solve per airfoil against Bernstein basis). |
| **D. PCA of Standardized Geometry Vectors** | Compact ($\sim 10\text{--}20$) | Captures maximum variance across the dataset orthogonally; linear and fast. | Modes depend on training distribution (must fit on **train split only**); modes are less physically intuitive than CST; sensitive to extreme thick outliers (`66% t/c`). | **Low–Medium** (standard `sklearn.decomposition.PCA` fitted strictly on train airfoils). |

### Recommended Representation Strategy for Phase 2
- **Primary Representation:** **Hybrid CST + Physics Descriptors** ($\sim 16\text{--}20$ CST weights: order-6 or order-7 Bernstein polynomials on upper & lower surfaces + $\Delta y_{\text{TE}}$, augmented with key physical descriptors: `max_thickness_c`, `x_max_thickness_c`, `max_camber_c`, `x_max_camber_c`, estimated leading-edge radius, and `te_gap`) + flow features ($\alpha$, $\log_{10}(Re)$, $N_{\text{crit}}$).
- **Ablation Baselines in Phase 2:** Compare against (i) descriptors-only and (ii) train-fitted PCA modes + descriptors on the exact same grouped validation folds to empirically prove the value of CST shape parameterization.

---

## 5. Recommended Initial Training Dataset Size & Hardware Plan

- **Observed Data Volume:** `768,542` scalar polar rows across `818` airfoils (`~940` rows/airfoil on average). Each row with ~25 float32 features is only `~100 bytes`, meaning the **entire 768k scalar dataset occupies ~80 MB in RAM** (or ~150 MB in float64) once extracted from JSON to Parquet/NumPy!
- **Hardware Capacity:** With **8 GB RAM** and **8 CPU cores** (plus **MPS GPU**), training on `100%` of the core dense regime (`~764k` rows across `818` airfoils, split ~70% train / ~15% val / ~15% unseen-airfoil test $\approx 535\text{k}$ train rows) is completely feasible in memory without subsampling!
- **Recommended Workflow:**
  1. First, build a fast deterministic **pilot subset** (~100k rows / ~150 grouped airfoils) for rapid pipeline verification and unit testing.
  2. Then train Phase 2 tabular baselines (**Ridge/ElasticNet**, **XGBoost**) on **CPU** (multi-threaded across 8 M1 cores) using the full grouped training partition (`~535k` rows), which runs in seconds to a few minutes.
  3. In Phase 3, benchmark **PyTorch MLP** on CPU vs. **Apple M1 MPS** (`torch.device("mps")`) using mini-batches (`batch_size=1024` or `2048`) to select the faster backend empirically.

---

## 6. Recommended Phase 2 Implementation Plan

1. **Compact Feature-Store Extraction (`src/data/build_tabular_dataset.py`):** Stream the 818 non-empty JSONs once into a compact Parquet file in `data/processed/` containing scalar polar targets (`Cl`, `Cd`, `Cm`, `Cdp`), flow variables (`alpha`, `Re`, `Ncrit`), and raw `100`-point coordinates (leaving out `Cp` arrays for now to keep size `< 50 MB`).
2. **Leak-Free Grouped Splitting (`src/data/split.py`):**
   - Build connected-component clusters of airfoils with `rms_y_diff < 1e-3` (keeping the 11 near-duplicate pairs together).
   - Perform stratified grouped split by thickness/camber regime into **Train (~70%) / Validation (~15%) / Unseen-Airfoil Test (~15%)** with fixed `random_seed=42`.
   - Separate the 0.47% sparse $Re/N_{\text{crit}}$ regimes (`Re` $\in \{2.31\times 10^5, 2\times 10^6, 5\times 10^6\}$ or $N_{\text{crit}} \in \{0, 1\}$) into a dedicated **out-of-distribution flow generalization probe**.
3. **Geometry Parameterization & Preprocessing (`src/geometry/parameterize.py`, `src/features/build_features.py`):**
   - Implement CST fitting (with reconstruction RMSE validation), aerodynamic descriptors, and train-only PCA ablation.
   - Apply $\log_{10}(Re)$ and fit `StandardScaler` on training data only.
4. **Baseline Models & Evaluation (`src/models/`, `src/evaluation/`):**
   - Train multi-output **Ridge Regression** (linear baseline), **Random Forest**, and **XGBoost** (with `MultiOutputRegressor` and separate tuned models for `Cl`, `Cd`, `Cm`).
   - Evaluate strictly on the unseen-airfoil **Validation** set using physical metrics (`MAE`, `RMSE`, $R^2$, drag counts $10^4 \Delta C_D$, and full polar curve reconstruction on unseen airfoils).
