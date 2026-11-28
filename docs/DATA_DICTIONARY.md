# Data Dictionary — NASA Airfoil Learning Dataset

This data dictionary documents every observed field in the extracted JSON files under `data/raw/extracted/json/*.json` (825 files total, 818 with non-empty `polars`) and the derived Phase 1 summary tables in `data/interim/`.

---

## 1. Raw JSON Schema (Per Airfoil File)

Each file `data/raw/extracted/json/<airfoil_name>.json` represents one 2D airfoil geometry and its XFOIL polar sweeps.

### 1.1 Top-Level Keys

| Field | Type | Units / Domain | Observed Presence | Description |
| :--- | :--- | :--- | :--- | :--- |
| `name` | `str` | Identifier | 825 / 825 files | Airfoil identifier and descriptive label (e.g., `n2414-il - NACA 2414`). |
| `xss` | `list[float]` | $x/c \in [0, 1]$ | 825 / 825 files (len=100) | Normalized chordwise $x$-coordinates on the upper (suction) surface, strictly increasing from LE ($0$) to TE ($1$). |
| `yss` | `list[float]` | $y/c$ (dimensionless) | 825 / 825 files (len=100) | Normalized vertical $y$-coordinates on the upper (suction) surface interpolated via PCHIP. |
| `xps` | `list[float]` | $x/c \in [0, 1]$ | 825 / 825 files (len=100) | Normalized chordwise $x$-coordinates on the lower (pressure) surface, strictly increasing from LE ($0$) to TE ($1$). |
| `yps` | `list[float]` | $y/c$ (dimensionless) | 825 / 825 files (len=100) | Normalized vertical $y$-coordinates on the lower (pressure) surface interpolated via PCHIP. |
| `polars` | `list[dict]` | List of operating points | 825 / 825 files (818 non-empty; 7 empty) | List of XFOIL operating-condition evaluations for this airfoil. |

### 1.2 Polar Record Keys (`polars[i]`)

Total records observed across all 818 non-empty files: **768,542**.

| Field | Type | Role | Observed Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `alpha` | `float` | Input (flow) | $[-19.75^\circ,\; +24.25^\circ]$ (177 unique) | Angle of attack in degrees. |
| `Re` | `float` | Input (flow) | $\{5\times 10^4, 10^5, 2\times 10^5, 2.31\times 10^5, 5\times 10^5, 10^6, 2\times 10^6, 5\times 10^6\}$ | Chord-based Reynolds number ($\rho V_\infty c / \mu$). |
| `Ncrit` | `float` | Input (flow/transition) | $\{0.0, 1.0, 5.0, 9.0\}$ | Critical amplification factor $N_{\text{crit}}$ in XFOIL's $e^N$ laminar-turbulent transition model. |
| `Cl` | `float` | **Primary Target** | $[-2.2899,\; +2.5113]$ | 2D sectional lift coefficient ($C_L$). |
| `Cd` | `float` | **Primary Target** | $[0.00265,\; 0.59188]$ | 2D total drag coefficient ($C_D = C_{Df} + C_{Dp}$). |
| `Cm` | `float` | **Primary Target** | $[-0.5010,\; +0.2780]$ | 2D quarter-chord pitching moment coefficient ($C_m$). |
| `Cdp` | `float` | Auxiliary Target | $[-0.00108,\; 0.59038]$ | 2D pressure (form) drag coefficient ($C_{Dp}$) reported by XFOIL. |
| `Cp_ss` | `list[float]` | Future Target | 100 values/record; 0 missing | Upper (suction) surface pressure coefficient $C_p(x/c)$ aligned with `xss`. |
| `Cp_ps` | `list[float]` | Future Target | 100 values/record; 0 missing | Lower (pressure) surface pressure coefficient $C_p(x/c)$ aligned with `xps`. |
| `alpha_min` | `float` | Metadata | Equal to `alpha` | Single-point XFOIL run metadata from `Step2_XfoilScrapedData.py`. |
| `alpha_max` | `float` | Metadata | Equal to `alpha` | Single-point XFOIL run metadata from `Step2_XfoilScrapedData.py`. |
| `alpha_step` | `int/float` | Metadata | Constant (`1`) | Single-point XFOIL run metadata from `Step2_XfoilScrapedData.py`. |

### 1.3 Variables Verified as Absent

- **`Mach` (Mach number):** Verified **absent** across all 825 JSON files (`mach_available = false`). Per NASA's `Step2_XfoilScrapedData.py`, XFOIL was invoked with `Mach=0` (incompressible regime).

---

## 2. Derived Phase 1 Interim Tables (`data/interim/`)

Created strictly read-only from the raw JSON files for inspection and plotting:

1. `airfoil_catalog.csv` (825 rows): File metadata, coordinate lengths, non-finite counts, and polar record counts per airfoil.
2. `aerodynamic_polars_summary.csv` (768,542 rows): Tabular polar records (`file_stem`, `airfoil_name`, `alpha`, `Cl`, `Cd`, `Cdp`, `Cm`, `Re`, `Ncrit`, `Cp` lengths) and non-destructive quality flag booleans (`has_invalid_scalar`, `flag_non_positive_cd`, `flag_extreme_cl`, `flag_extreme_cd`, `flag_extreme_cm`, `flag_cdp_gt_cd`, `flag_non_positive_re`).
3. `geometry_validation.csv` (825 rows): Per-airfoil ordering checks, LE/TE gaps, chord normalization checks, surface-crossing checks, and computed descriptors (`max_thickness_c`, `x_max_thickness_c`, `max_camber_c`, `x_max_camber_c`).
