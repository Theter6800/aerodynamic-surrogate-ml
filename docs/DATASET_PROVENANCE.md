# Dataset Provenance & Licensing

## 1. Official Source & Attribution

- **Dataset Name:** NASA Airfoil Learning Dataset (Unprocessed XFOIL & Geometry JSON Archive)
- **Official Repository:** <https://github.com/nasa/airfoil-learning>
- **Raw Archive URL:** <https://nasa-public-data.s3.amazonaws.com/plot3d_utilities/airfoil-learning-dataset.zip>
- **Original Geometry & Polar Source (per NASA repository documentation):** Scraped from `airfoil-tools.com` via `generate_xfoil/Step1_GatherData.py` and evaluated/interpolated with XFOIL (`Step2_XfoilScrapedData.py`).

## 2. Acquisition Record (Phase 1)

- **Acquisition Timestamp (UTC):** `2026-11-27T09:01:14.996130+00:00`
- **HTTP Status:** `200 OK`
- **Remote `Last-Modified`:** `Thu, 03 Feb 2022 22:53:43 GMT`
- **Remote `ETag`:** `"1396181b41e9c3c72ceb8059189c38db-92"`
- **Archive Relative Path:** `data/raw/airfoil-learning-dataset.zip`
- **Archive Size:** `1,569,105,133` bytes (`1.569 GB` / `1.461 GiB`)
- **Archive SHA-256 Checksum:** `6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39`
- **Extracted Relative Directory:** `data/raw/extracted/`
- **Extracted Contents:** `825` JSON files (`5,993,899,498` uncompressed bytes / `5.994 GB` / `5.582 GiB`)
- **Acquisition Script:** [src/data/acquire.py](file:///Users/anirudh/aerodynamic-surrogate-ml/src/data/acquire.py)
- **Machine-Readable Provenance Record:** [reports/metrics/dataset_provenance.json](file:///Users/anirudh/aerodynamic-surrogate-ml/reports/metrics/dataset_provenance.json)

## 3. Licensing & Usage Terms

- **Repository License:** **NASA Open Source Agreement v1.3 (`NASA-1.3`)** (as declared in the official `nasa/airfoil-learning` `README.md`: <https://opensource.org/licenses/NASA-1.3>).
- **Preservation Policy:**
  - The original archive `data/raw/airfoil-learning-dataset.zip` and all 825 extracted JSON files under `data/raw/extracted/` are preserved unmodified.
  - All derived tables (`data/interim/`) and future feature/split artifacts (`data/processed/`) are stored separately.
  - Raw archives, extracted JSONs, and generated model binaries are excluded from version control via `.gitignore`.

## 4. Solver Provenance & Fidelity Caveat

Per NASA's `generate_xfoil/Step2_XfoilScrapedData.py` documentation:
- Aerodynamic coefficients ($C_L$, $C_D$, $C_{Dp}$, $C_m$) and surface pressure distributions ($C_{p,ss}$, $C_{p,ps}$) are generated using **XFOIL** (incompressible/low-subsonic potential-flow panel method coupled with an integral boundary-layer solver and $e^N$ transition criterion, with `Mach=0` in the NASA generation script).
- Surface coordinates and $C_p$ arrays are interpolated onto a fixed grid via **PCHIP** (`pchip`).
- These labels are **computational XFOIL predictions**, not wind-tunnel experimental measurements or Navier–Stokes (RANS/LES) CFD simulations.
