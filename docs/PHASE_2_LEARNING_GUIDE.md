# Phase 2 Learning Guide: Geometry Parameterization, Leak-Free Splits & Tabular Surrogates

This guide explains the mathematical and ML engineering concepts implemented in Phase 2 of our aerodynamic surrogate pipeline.

---

## 1. Connected-Component Clustering for Near-Duplicate Geometries

In Phase 1 we discovered that `11` airfoil pairs have almost identical shapes ($\text{RMS }\Delta(y/c) < 10^{-3}$), such as `a63a108c-il` and `ames02-il` ($\text{RMS } = 1.15 \times 10^{-5}$).

If we grouped only by airfoil name (`file_stem`), one member of a near-duplicate pair could land in `train` and the other in `val` or `test`—causing **silent geometry leakage**.

To prevent this, we construct an undirected **similarity graph**:
- Nodes = the `818` active valid airfoils.
- Edge between $(i, j)$ if $\text{RMS}(y_i - y_j) < 10^{-3}$.
- **Connected components** yield `807` geometry clusters. Every cluster is assigned atomically to `train`, `val`, or `test`, stratified across thickness and camber quantiles so all three splits have balanced aerodynamic geometry distributions.

---

## 2. Kulfan Class Shape Transformation (CST)

The **Class Shape Transformation (CST)** (Kulfan, 2008) is an industry-standard aerospace parameterization that represents smooth upper and lower airfoil curves with a small number of weights:

$$y(x/c) = C(x/c) \cdot S(x/c) + \frac{x}{c}\, y_{\text{TE}}$$

where:
- **Class Function:** $C(\xi) = \xi^{N_1} (1 - \xi)^{N_2}$ with $N_1 = 0.5, N_2 = 1.0$ for subsonic round-nose, sharp/wedged-tail airfoils. Notice $\xi^{0.5}$ naturally produces an infinite vertical slope ($dy/dx \to \infty$) at the leading edge ($\xi \to 0$) and finite trailing-edge wedge angle as $\xi \to 1$.
- **Shape Function:** A weighted sum of order-$n$ **Bernstein polynomials**:
  $$S(\xi) = \sum_{k=0}^{n} A_k \binom{n}{k} \xi^k (1 - \xi)^{n-k}$$
- **Trailing-Edge Offset:** Adding $\xi\, y_{\text{TE}}$ handles open/blunt trailing edges (`te_gap > 0`) and cambered trailing edges cleanly.

With order $n = 7$, each surface has $n + 1 = 8$ Bernstein coefficients plus $y_{\text{TE}}$, yielding `18` smooth CST parameters total. Because $y(\xi)$ is linear in the weights $A_k$, fitting an airfoil reduces to a fast regularized linear least-squares solve!

---

## 3. Physics Descriptors vs. Train-Only PCA vs. CST

- **Geometric Descriptors:** Direct aerodynamic quantities ($t/c_{\max}$, $x_{t/c}$, camber, estimated leading-edge radius $R_{\text{LE}}$, trailing-edge wedge angle, cross-sectional area). Highly interpretable, low-dimensional (`14` features), but cannot distinguish subtle local curvature changes.
- **Train-Only PCA:** Compresses standardized 200-point geometry vectors into orthogonal linear modes. Crucially, both `StandardScaler` and `PCA` **must be fitted exclusively on training airfoils** (`571` airfoils) before transforming `val` and `test`; fitting PCA on all `818` airfoils would leak validation/test shape statistics into training features.
- **CST + Descriptors (Hybrid):** Combines smooth global/local shape control (CST) with explicit physical summaries (thickness, camber, LE radius, TE wedge) that decision trees can split on directly without reconstructing nonlinear combinations of Bernstein weights.

---

## 4. Linear Baseline (Ridge Regression) vs. Tree Ensembles (RF & XGBoost)

- **Ridge Regression ($\ell_2$-regularized linear model):** Fits $\hat{y} = \mathbf{w}^T \tilde{\mathbf{x}} + b$ on standardized features. Fast and interpretable, but inherently linear in inputs—cannot capture nonlinear stall, $C_D(\alpha^2)$ polar curvature, or coupled $(Re, \alpha)$ viscous boundary-layer shifts without manual basis expansion.
- **Random Forest:** Trains an ensemble of deep decision trees on bootstrap samples (bagging) and averages predictions. Captures nonlinear interactions well, though deep trees on $534\text{k}$ rows are memory- and compute-intensive and cannot extrapolate linearly outside training bounds.
- **XGBoost (Histogram Gradient Boosted Decision Trees):** Sequentially adds shallow trees (`max_depth=8`, `tree_method='hist'`) that correct residual errors of previous trees. Fast on multi-core CPUs, memory-efficient via quantile binning, and typically one of the strongest tabular baselines for scientific surrogate benchmarks.

---

## 5. Why Predicting $\log_{10}(C_D)$ Matters Physically

Unlike $C_L \in [-2.3, +2.5]$ and $C_m \in [-0.50, +0.28]$, the drag coefficient $C_D$ is:
1. **Strictly positive** ($C_D > 0$ physically).
2. **Multi-scale across two orders of magnitude:** Low-drag cruise points sit near $C_D \approx 0.004\text{--}0.015$ ($40\text{--}150$ drag counts, where $1\text{ count} = 10^{-4}$), whereas deep-stall points reach $C_D \approx 0.20\text{--}0.59$ ($2000\text{--}5900$ counts).

If a regressor minimizes MSE directly on linear $C_D$, a $0.05$ error at deep stall dominates the loss by $(0.05 / 0.001)^2 = 2500\times$ relative to a $10$-count error at cruise, and predictions near $C_{D,\min}$ can even turn negative!

Training on $z = \log_{10}(C_D)$ and inverting via $\hat{C}_D = 10^{\hat{z}}$:
- **Mathematically guarantees $\hat{C}_D > 0$ everywhere.**
- **Optimizes relative (percentage) drag error**, aligning training gradients with aerospace drag-count accuracy across cruise and climb regimes.

---

## 6. Validation Discipline & Holding Out the Test Set

In Phase 2, we compare representations (`descriptors`, `pca_descriptors`, `cst_descriptors`), target transforms (`linear` vs. `log10(Cd)`), and model families (`Ridge`, `RandomForest`, `XGBoost`) **exclusively on the `val` partition** (`123` unseen airfoils). The `test` partition (`124` unseen airfoils) remains completely untouched until final evaluation after Phase 3 neural surrogate development.
