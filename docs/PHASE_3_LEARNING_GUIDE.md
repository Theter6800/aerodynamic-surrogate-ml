# Phase 3 Learning Guide: Deep Learning Surrogates, Hardware Benchmarking & Held-Out Evaluation

This guide explains the neural architectures, training techniques, hardware benchmarking, and evaluation practices introduced in Phase 3.

---

## 1. Empirical Hardware Selection (CPU vs. Apple Silicon MPS)

Apple Silicon (M1) integrates CPU cores and a Metal Performance Shaders (MPS) GPU in unified memory. However, GPU acceleration is **not automatically faster** for every workload:
- For **small tabular MLPs** (`in_dim = 51`, `hidden_dim = 256`), Python `DataLoader` batch-transfer overhead and Metal kernel launch latency can compete with raw matrix-multiply speedups.
- For **larger models or 1D convolutions** (`AirfoilConvSurrogate`), GPU parallelism can shift the balance.

Measuring epoch wall-clock time empirically (`warmup + measured epochs`) on identical batches before full training ensures we choose the faster backend based on observed throughput rather than guesswork.

---

## 2. Residual MLP (`ResNetMLP`) for Scientific Tabular Data

Standard deep MLPs can suffer from vanishing gradients or unstable optimization when layers get deeper. A **Residual Block** adds a skip connection around each transformation:

$$\mathbf{h}_{l+1} = \mathbf{h}_l + \mathcal{F}(\text{LayerNorm}(\mathbf{h}_l))$$

Why this works well for aerodynamic surrogates:
- **LayerNorm + SiLU (Swish):** Smooth, infinitely differentiable activations ($x \cdot \sigma(x)$) yield smooth derivatives $\partial \hat{C}_L / \partial \alpha$ and $\partial \hat{C}_m / \partial \alpha$, unlike ReLU's piecewise-linear kinks or decision trees' step-function boundaries.
- **Identity skip paths:** Allow the network to preserve linear aerodynamic trends (such as thin-airfoil lift slope $C_L \propto \alpha$) while stacking nonlinear viscous corrections (stall roll-off, laminar drag bucket, separation-bubble moment shifts).

---

## 3. Dual-Branch 1D-CNN (`AirfoilConvSurrogate`)

Instead of relying solely on hand-engineered CST or PCA coordinates, a **1D Convolutional Neural Network (1D-CNN)** reads the raw ordered airfoil surface profiles $(y_{\text{upper}}(x), y_{\text{lower}}(x))$ as a 2-channel sequence of length 100:
- Local 1D filters detect leading-edge curvature, suction-peak slope, reflex camber, and trailing-edge thickness directly from geometry.
- **Late fusion:** The pooled geometric embedding is concatenated with scaled flow conditions ($\alpha$, $\log_{10} Re$, $N_{\text{crit}}$) and scalar descriptors before the prediction head.

Comparing `ResNetMLP` (CST + PCA + descriptors) against `AirfoilConvSurrogate` (raw coordinates) on unseen validation airfoils tests whether explicit aerospace parameterization or end-to-end convolutional feature extraction generalizes better on `~571` training airfoils.

---

## 4. Huber / Smooth-L1 Loss vs. MSE on Noisy Solver Data

In Phase 1 we saw that XFOIL occasionally produces single-point convergence spikes (`e332-il`, `goe10k-il`) and steep post-stall jumps.
- **MSE (L2) loss** squares residuals: a single 500-count XFOIL outlier creates a huge gradient spike that can pull the shared representation away from clean cruise polars.
- **Smooth-L1 / Huber loss** acts quadratically (like MSE) for small errors ($|e| < \beta$)—preserving smooth accuracy near the mean—and linearly (like MAE) for large outliers ($|e| \ge \beta$), bounding outlier gradient magnitude.

---

## 5. Why Neural + Tree Ensembles Are Complementary

- **XGBoost (`hist`):** Excels at axis-aligned splits on physical thresholds ($Re$, $N_{\text{crit}}$, $t/c$), capturing sharp transition and stall regime shifts cleanly, but produces piecewise-constant staircases along $\alpha$.
- **PyTorch `ResNetMLP`:** Produces $C^\infty$-smooth curves along $\alpha$ and interpolates smoothly across geometry space, though individual extreme airfoils can be slightly harder for a global smooth function to memorize.

Blending predictions from diverse model families (`w * MLP + (1 - w) * XGBoost`, averaged in $\log_{10}(C_D)$ space for drag) often reduces variance and improves generalization on completely unseen airfoils—provided the blend weight is selected strictly on **`val`** before touching **`test`**.

---

## 6. Single-Shot Held-Out Test Evaluation Discipline

Why do we evaluate **`test`** only **once** at the very end?
- Every time you compare models, tune `huber_beta`, adjust `epochs`, or pick an ensemble weight on a dataset, you leak information from that dataset into your design choices.
- Keeping **`val`** for all tuning/selection and locking the winning pipeline before running **`src/evaluation/final_eval.py`** guarantees that the `test` metrics (`124` unseen airfoils, `116,717` rows) are an unbiased estimate of real-world generalization to novel airfoil geometries.
