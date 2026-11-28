# Data Quality Report — Phase 1

**Dataset:** NASA Airfoil Learning Dataset (`825` JSON files, `768,542` XFOIL polar records)  
**Inspection Scripts:** [src/data/inspect_dataset.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/data/inspect_dataset.py), [src/geometry/validate.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/geometry/validate.py)  
**Diagnostic Figures:** [dataset_aerodynamic_overview.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/dataset_aerodynamic_overview.png), [anomalous_cases_diagnostics.png](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/figures/anomalous_cases_diagnostics.png)

---

## 1. Executive Data Quality Summary

Overall, the extracted NASA Airfoil Learning archive is structurally clean and standardized:
- **0** JSON parse errors across all `825` files.
- **0** missing, `NaN`, or non-finite values in geometry coordinates (`xss`, `yss`, `xps`, `yps`), scalar aerodynamic variables (`alpha`, `Cl`, `Cd`, `Cdp`, `Cm`, `Re`, `Ncrit`), or pressure distributions (`Cp_ss`, `Cp_ps`).
- **0** duplicate `(airfoil, Re, Ncrit, alpha)` polar rows.
- **100%** of airfoils are pre-interpolated onto `100` suction-side and `100` pressure-side chordwise stations on $x/c \in [0, 1]$.

However, **six concrete scientific and ML data-quality findings** were uncovered during Phase 1 inspection that directly govern Phase 2 data curation and splitting.

---

## 2. Geometry Quality Findings

### 2.1 Malformed / Surface-Crossing Geometry (`1` airfoil)
- **`ua79sfm-il - UNIVERSITY OF ALBERTA UA 79-SF-187 AIRFOIL MAIN ELEMENT`** failed the interior thickness check:
  - `min_interior_thickness = -0.01449` (suction and pressure surfaces cross near the aft cove/trailing region)
  - `te_gap = -0.04742`
  - **Impact:** This airfoil also has **0 polar records** (`n_polars = 0`), so it naturally drops out of aerodynamic training/evaluation, and must be excluded from geometry-only statistics or PCA fitting.

### 2.2 Airfoils with Zero Polar Records (`7` airfoils)
Seven airfoils contain valid or malformed geometry arrays (`100` points per surface) but **empty `polars: []`** lists (likely because XFOIL failed to converge for all attempted polars during NASA's scraping/generation run):
1. `dsma523a-il - DSMA-523A AIRFOIL`
2. `fx3-il - WORTMANN FX 3 AIRFOIL`
3. `fx63147-il - FX 63-147 AIRFOIL`
4. `kenmar-il - KENNEDY AND MARSDEN AIRFOIL`
5. `la203a-il - DOUGLAS LA203A AIRFOIL`
6. `prandtl-d-root-ns - Prandtl-D root - NASA Preliminary Research Aerodynamic Design To Lower Drag`
7. `ua79sfm-il - UNIVERSITY OF ALBERTA UA 79-SF-187 AIRFOIL MAIN ELEMENT`

**Actionable note:** Only **818 airfoils** contribute aerodynamic labels.

### 2.3 Extreme Thick and Blunt Trailing-Edge Shapes
Several valid airfoils are non-traditional thick structural or wind-turbine root sections rather than thin cruise airfoils:
- `fx79w660a-il - FX 79-W-660A`: $t/c_{\max} = 66.43\%$, `te_gap` $= 8.48\%$ chord (`Cd` $\approx 0.30$–$0.32$ even at low $\alpha$).
- `ah93w480b-il - AH 93-W-480B`: $t/c_{\max} = 47.84\%$, `te_gap` $= 23.39\%$ chord (blunt trailing edge).
- `e863-il - EPPLER 863 STRUT AIRFOIL`: $t/c_{\max} = 35.73\%$.
- Thin extreme: `sc20402-il - NASA SC(2)-0402 AIRFOIL` ($t/c_{\max} = 2.00\%$).

### 2.4 Near-Duplicate Airfoil Geometries (`11` pairs at `rms_y_diff < 1e-3`)
Zero exact byte-level duplicates exist, **but 11 airfoil pairs have nearly indistinguishable shapes** ($\text{RMS }\Delta(y/c) < 10^{-3}$ across 200 stations):

| Airfoil A | Airfoil B | RMS $\Delta(y/c)$ | Max $|\Delta(y/c)|$ |
| :--- | :--- | ---: | ---: |
| `a63a108c-il - NASA_AMES 63A108 MOD C AIRFOIL` | `ames02-il - NASA_AMES A-02 AIRFOIL` | $1.15 \times 10^{-5}$ | $5.02 \times 10^{-5}$ |
| `fx60100-il - FX 60-100 AIRFOIL` | `fx60100sm-il - FX60-100 10.0% smoothed` | $2.26 \times 10^{-4}$ | $1.42 \times 10^{-3}$ |
| `fx6617a2-il - FX 66-17AII-182 AIRFOIL` | `fx66182-il - FX 66-182 AIRFOIL` | $2.31 \times 10^{-4}$ | $1.36 \times 10^{-3}$ |
| `b707d-il - BOEING 707 .54 SPAN AIRFOIL` | `kc135d-il - KC-135 BL351.6 AIRFOIL` | $2.67 \times 10^{-4}$ | $3.00 \times 10^{-3}$ |
| `goe533-il - GOE 533 AIRFOIL` | `goe553-il - GOE 553 AIRFOIL` | $4.17 \times 10^{-4}$ | $1.43 \times 10^{-3}$ |
| `fx711525-il - FX 71-L-150_25 AIRFOIL` | `fx71l150-il - FX 71-L-150_30 AIRFOIL` | $6.07 \times 10^{-4}$ | $1.64 \times 10^{-3}$ |
| `giiif-il - GIII BL145 AIRFOIL` | `giiih-il - GIII BL207 AIRFOIL` | $6.61 \times 10^{-4}$ | $1.54 \times 10^{-3}$ |
| `j5012-il - J5012   12%` | `m3-il - NACA M3 AIRFOIL` | $7.69 \times 10^{-4}$ | $2.00 \times 10^{-3}$ |
| `n63010a-il - NACA 63A010 AIRFOIL` | `naca64a010-il - NACA 64A-010 10.0%` | $7.72 \times 10^{-4}$ | $1.34 \times 10^{-3}$ |
| `fx76100-il - WORTMANN FX 76-100` | `naca0010-il - NACA 0010` | $8.42 \times 10^{-4}$ | $2.07 \times 10^{-3}$ |
| `hq259-il - HQ 2.5_9 AIRFOIL` | `hq259b-il - HQ 2.5_9 B AIRFOIL` | $9.02 \times 10^{-4}$ | $3.05 \times 10^{-3}$ |

**Leakage implication:** In Phase 2, we MUST cluster connected components of near-duplicate pairs (e.g., `a63a108c-il` & `ames02-il`, `b707d-il` & `kc135d-il`, `fx76100-il` & `naca0010-il`) so each cluster is assigned atomically to a single train, validation, or test split.

---

## 3. Aerodynamic & Flow-Condition Quality Findings

### 3.1 Imbalanced Flow-Condition Coverage (`Re` $\times$ `Ncrit`)
- **Core dense matrix (99.53% of data = 764,933 rows):**
  $Re \in \{5\times 10^4, 10^5, 2\times 10^5, 5\times 10^5, 10^6\} \times N_{\text{crit}} \in \{5, 9\}$ covers **805 to 817 airfoils** per cell.
- **Sparse edge regimes (0.47% of data = 3,609 rows across only 1–4 airfoils each):**
  - $N_{\text{crit}} = 0.0$: 170 records (1–3 airfoils)
  - $N_{\text{crit}} = 1.0$: 2,026 records (4 airfoils)
  - $Re = 2.31 \times 10^5, N_{\text{crit}} = 9.0$: 100 records (1 airfoil)
  - $Re = 2 \times 10^6, N_{\text{crit}} = 9.0$: 510 records (4 airfoils)
  - $Re = 5 \times 10^6, N_{\text{crit}} = 9.0$: 473 records (4 airfoils)

**Implication:** A model evaluated globally could look strong on the core $Re \in [5\times 10^4, 10^6], N_{\text{crit}} \in \{5, 9\}$ grid while failing silently on the 1–4 airfoils at $Re \ge 2\times 10^6$ or $N_{\text{crit}} \in \{0, 1\}$. Phase 2 should analyze whether to restrict the primary benchmark domain to the dense 10-cell grid and treat sparse $Re / N_{\text{crit}}$ values as explicit extrapolation tests.

### 3.2 Potential XFOIL Numerical Glitches & Outliers (Preserved, Not Removed)
Consistent with Phase 1 policy, no unusual samples were deleted:
1. **Single-point $C_D$ spike (`e332-il`, $Re=10^6, N_{\text{crit}}=9$):** At $\alpha = -3.0^\circ$, $C_D$ jumps by $+0.15118$ over $0.25^\circ$ and immediately drops by $-0.15774$ at $\alpha = -2.75^\circ$ — a classic single-point XFOIL boundary-layer convergence artifact.
2. **Extreme single-point outlier (`goe10k-il`, $Re=10^6, N_{\text{crit}}=9, \alpha = 3.75^\circ$):** Reports $C_L = 2.1728, C_D = 0.59188, C_{Dp} = 0.59038, C_m = -0.5010$ (the global maximum $C_D$ and minimum $C_m$ in the entire dataset).
3. **Negative pressure drag (`Cdp < 0`):** 2 records in `fx61163-il` at $Re=10^6, N_{\text{crit}}=0.0$ ($\alpha = -8.0^\circ, -7.75^\circ$) report $C_{Dp} = -0.00051$ and $-0.00108$ (while total $C_D$ remains positive at $0.00515$ and $0.00466$).
4. **Steep stall / laminar separation bubble jumps:** `50` sharp polar step transitions across `42` airfoils (`|dCl| > 0.8` or `|dCd| > 0.1` or `|dCm| > 0.15` over $\Delta\alpha \le 1^\circ$), reflecting real low-$Re$ bubble bursting or XFOIL post-stall non-smoothness.
