"""Interactive Streamlit dashboard for 2D Airfoil Aerodynamic Surrogate Modelling.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.features.build_features import get_project_root
from src.models.predict import (
    AirfoilGeometry,
    AirfoilSurrogatePredictor,
    generate_naca4_airfoil,
    parse_airfoil_dat_text,
)


ROOT = get_project_root()


@st.cache_resource
def load_predictor() -> AirfoilSurrogatePredictor:
    """Cache loaded PyTorch surrogate and preprocessors across UI interactions."""
    return AirfoilSurrogatePredictor(root=ROOT)


@st.cache_data
def load_splits_catalog() -> pd.DataFrame:
    """Load airfoil split catalog (train / val / test)."""
    return pd.read_csv(ROOT / "data" / "processed" / "airfoil_splits.csv")


@st.cache_data
def load_core_polars_for_airfoil(file_stem: str) -> pd.DataFrame:
    """Load XFOIL reference polars for a specific dataset airfoil."""
    df = pd.read_parquet(
        ROOT / "data" / "processed" / "polars_core.parquet",
        filters=[("file_stem", "==", file_stem)],
    )
    return df


@st.cache_data
def load_benchmark_metrics() -> dict:
    """Load Phase 2 and Phase 3 validation/test summaries."""
    p2_path = ROOT / "reports" / "metrics" / "phase2_validation_results.json"
    p3_val_path = ROOT / "reports" / "metrics" / "phase3_validation_results.json"
    p3_test_path = ROOT / "reports" / "metrics" / "phase3_final_test_results.json"
    return {
        "p2": json.loads(p2_path.read_text(encoding="utf-8")),
        "p3_val": json.loads(p3_val_path.read_text(encoding="utf-8")),
        "p3_test": json.loads(p3_test_path.read_text(encoding="utf-8")),
    }


def _plot_airfoil_shape(geom: AirfoilGeometry, compare_geom: Optional[AirfoilGeometry] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.plot(geom.xss, geom.yss, color="#1f77b4", lw=2.0, label=geom.name)
    ax.plot(geom.xps, geom.yps, color="#1f77b4", lw=2.0)
    ax.fill_between(geom.xss, geom.yps, geom.yss, color="#1f77b4", alpha=0.12)
    if compare_geom is not None:
        ax.plot(compare_geom.xss, compare_geom.yss, color="#d62728", lw=1.8, ls="--", label=compare_geom.name)
        ax.plot(compare_geom.xps, compare_geom.yps, color="#d62728", lw=1.8, ls="--")
    ax.axhline(0.0, color="gray", lw=0.7, ls=":")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.set_title("Airfoil Geometry Profile")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _plot_polars(
    pred_df: pd.DataFrame,
    ref_df: Optional[pd.DataFrame] = None,
    compare_df: Optional[pd.DataFrame] = None,
    primary_label: str = "Surrogate Prediction",
    compare_label: str = "Comparison Airfoil",
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    ax_cl, ax_cd, ax_cm, ax_ld = axes.ravel()

    # CL vs alpha
    ax_cl.plot(pred_df["alpha"], pred_df["Cl_pred"], color="#1f77b4", lw=2.2, label=primary_label)
    if ref_df is not None and not ref_df.empty:
        ax_cl.scatter(ref_df["alpha"], ref_df["Cl"], color="black", s=18, zorder=4, label="XFOIL Truth")
    if compare_df is not None:
        ax_cl.plot(compare_df["alpha"], compare_df["Cl_pred"], color="#d62728", lw=2.0, ls="--", label=compare_label)
    ax_cl.set_title("Lift Coefficient (CL vs alpha)")
    ax_cl.set_xlabel("alpha (deg)")
    ax_cl.set_ylabel("CL")
    ax_cl.grid(True, alpha=0.3)
    ax_cl.legend(fontsize=8)

    # CD vs alpha
    ax_cd.plot(pred_df["alpha"], pred_df["Cd_pred"], color="#1f77b4", lw=2.2, label=primary_label)
    if ref_df is not None and not ref_df.empty:
        ax_cd.scatter(ref_df["alpha"], ref_df["Cd"], color="black", s=18, zorder=4, label="XFOIL Truth")
    if compare_df is not None:
        ax_cd.plot(compare_df["alpha"], compare_df["Cd_pred"], color="#d62728", lw=2.0, ls="--", label=compare_label)
    ax_cd.set_title("Drag Coefficient (CD vs alpha)")
    ax_cd.set_xlabel("alpha (deg)")
    ax_cd.set_ylabel("CD")
    ax_cd.grid(True, alpha=0.3)

    # Cm vs alpha
    ax_cm.plot(pred_df["alpha"], pred_df["Cm_pred"], color="#1f77b4", lw=2.2, label=primary_label)
    if ref_df is not None and not ref_df.empty:
        ax_cm.scatter(ref_df["alpha"], ref_df["Cm"], color="black", s=18, zorder=4, label="XFOIL Truth")
    if compare_df is not None:
        ax_cm.plot(compare_df["alpha"], compare_df["Cm_pred"], color="#d62728", lw=2.0, ls="--", label=compare_label)
    ax_cm.set_title("Pitching Moment (Cm vs alpha)")
    ax_cm.set_xlabel("alpha (deg)")
    ax_cm.set_ylabel("Cm")
    ax_cm.grid(True, alpha=0.3)

    # Drag Polar (CL vs CD)
    ax_ld.plot(pred_df["Cd_pred"], pred_df["Cl_pred"], color="#1f77b4", lw=2.2, label=primary_label)
    if ref_df is not None and not ref_df.empty:
        ax_ld.scatter(ref_df["Cd"], ref_df["Cl"], color="black", s=18, zorder=4, label="XFOIL Truth")
    if compare_df is not None:
        ax_ld.plot(compare_df["Cd_pred"], compare_df["Cl_pred"], color="#d62728", lw=2.0, ls="--", label=compare_label)
    ax_ld.set_title("Drag Polar (CL vs CD)")
    ax_ld.set_xlabel("CD")
    ax_ld.set_ylabel("CL")
    ax_ld.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def _airfoil_selector_ui(
    key_prefix: str,
    predictor: AirfoilSurrogatePredictor,
    splits_df: pd.DataFrame,
    default_mode: str = "Dataset Airfoil (Unseen Test/Val)",
) -> tuple[AirfoilGeometry, Optional[str]]:
    mode = st.radio(
        "Airfoil Input Source",
        ["Dataset Airfoil (Unseen Test/Val)", "Parametric NACA 4-Digit", "Upload .dat / .txt Coordinates"],
        index=["Dataset Airfoil (Unseen Test/Val)", "Parametric NACA 4-Digit", "Upload .dat / .txt Coordinates"].index(default_mode),
        key=f"{key_prefix}_mode",
    )

    if mode == "Dataset Airfoil (Unseen Test/Val)":
        split_choice = st.selectbox("Dataset Partition", ["test", "val", "train"], index=0, key=f"{key_prefix}_split")
        sub = splits_df[splits_df["split"] == split_choice].sort_values("file_stem")
        stem = st.selectbox("Select Airfoil", sub["file_stem"].tolist(), key=f"{key_prefix}_stem")
        return predictor.load_dataset_airfoil(stem), stem

    if mode == "Parametric NACA 4-Digit":
        c1, c2, c3 = st.columns(3)
        camber = c1.slider("Max Camber (%c)", 0, 9, 2 if key_prefix == "p1" else 4, key=f"{key_prefix}_m")
        pos = c2.slider("Camber Pos (10%c)", 0 if camber == 0 else 1, 7, 4 if camber > 0 else 0, key=f"{key_prefix}_p")
        thick = c3.slider("Thickness (%c)", 4, 24, 12, key=f"{key_prefix}_t")
        if camber == 0:
            pos = 0
        code = f"{camber}{pos}{thick:02d}"
        return generate_naca4_airfoil(code=code), None

    uploaded = st.file_uploader("Upload Selig or Lednicer airfoil file (.dat / .txt)", type=["dat", "txt"], key=f"{key_prefix}_up")
    if uploaded is None:
        st.info("No file uploaded yet — defaulting to NACA 2412 preview.")
        return generate_naca4_airfoil("2412"), None
    text = uploaded.read().decode("utf-8", errors="replace")
    return parse_airfoil_dat_text(text, name=uploaded.name), None


def main() -> None:
    st.set_page_config(page_title="2D Airfoil Aerodynamic Surrogate", layout="wide")
    st.title("2D Airfoil Aerodynamic Surrogate Modelling")
    st.caption(
        "PyTorch ResNetMLP trained on XFOIL-generated polars (NASA Airfoil Learning Dataset, Mach = 0). "
        "Evaluated strictly on leak-free unseen airfoil geometries."
    )

    predictor = load_predictor()
    splits_df = load_splits_catalog()
    benchmarks = load_benchmark_metrics()

    tab1, tab2, tab3 = st.tabs(
        ["Interactive Polar Explorer", "Compare Two Airfoils", "Model Benchmarks & Diagnostics"]
    )

    with tab1:
        col_left, col_right = st.columns([1.05, 1.95])
        with col_left:
            st.subheader("1. Airfoil & Flow Setup")
            try:
                geom, selected_stem = _airfoil_selector_ui("p1", predictor, splits_df)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Geometry error: {exc}")
                st.stop()

            re_val = st.select_slider(
                "Reynolds Number (Re)",
                options=[50_000, 100_000, 200_000, 350_000, 500_000, 750_000, 1_000_000, 2_000_000],
                value=500_000,
            )
            ncrit_val = st.select_slider("Transition Ncrit", options=[1.0, 5.0, 7.0, 9.0], value=9.0)
            a_min, a_max = st.slider("Angle of Attack Range (deg)", -18.0, 20.0, (-12.0, 18.0), step=0.5)
            a_step = st.selectbox("Alpha Step (deg)", [0.25, 0.5, 1.0], index=1)

            alphas = np.arange(a_min, a_max + 1e-9, a_step)
            t0 = time.perf_counter()
            pred_df, meta = predictor.predict_polar(geom, alphas, reynolds=float(re_val), ncrit=float(ncrit_val))
            infer_ms = (time.perf_counter() - t0) * 1000.0

            for w in meta["warnings"]:
                st.warning(w)

            desc = meta["descriptors"]
            st.markdown("**Computed Geometric Descriptors**")
            d1, d2, d3 = st.columns(3)
            d1.metric("Max t/c", f"{desc['max_thickness_c']*100:.2f}%")
            d2.metric("Max Camber", f"{desc['max_camber_c']*100:.2f}%")
            d3.metric("CST RMSE", f"{meta['cst_recon_rmse']:.2e}")

        with col_right:
            st.pyplot(_plot_airfoil_shape(geom))

            ref_df = None
            if selected_stem is not None:
                all_ref = load_core_polars_for_airfoil(selected_stem)
                ref_sub = all_ref[np.isclose(all_ref["Re"], re_val) & np.isclose(all_ref["Ncrit"], ncrit_val)]
                if not ref_sub.empty:
                    ref_df = ref_sub.sort_values("alpha")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Predicted CL_max", f"{pred_df['Cl_pred'].max():.3f}")
            k2.metric("Min CD (Counts)", f"{pred_df['Cd_pred'].min()*1e4:.1f}")
            k3.metric("Max (L/D)", f"{pred_df['L_D_pred'].max():.1f}")
            k4.metric("Sweep Latency", f"{infer_ms:.2f} ms")

            st.pyplot(_plot_polars(pred_df, ref_df=ref_df, primary_label=f"{geom.name} (Surrogate)"))

            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predicted Polar (CSV)",
                data=csv_bytes,
                file_name=f"{geom.name.replace(' ', '_')}_Re{re_val}_Ncrit{ncrit_val:g}.csv",
                mime="text/csv",
            )

    with tab2:
        st.subheader("Side-by-Side Airfoil Comparison")
        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("**Airfoil A (Blue Solid)**")
            geom_a, _ = _airfoil_selector_ui("cmp_a", predictor, splits_df, default_mode="Parametric NACA 4-Digit")
        with c_b:
            st.markdown("**Airfoil B (Red Dashed)**")
            geom_b, _ = _airfoil_selector_ui("cmp_b", predictor, splits_df, default_mode="Parametric NACA 4-Digit")

        re_cmp = st.select_slider("Comparison Re", options=[50_000, 100_000, 200_000, 500_000, 1_000_000], value=500_000, key="re_cmp")
        nc_cmp = st.select_slider("Comparison Ncrit", options=[5.0, 9.0], value=9.0, key="nc_cmp")
        alphas_cmp = np.arange(-12.0, 18.5, 0.5)
        df_a, _ = predictor.predict_polar(geom_a, alphas_cmp, reynolds=float(re_cmp), ncrit=float(nc_cmp))
        df_b, _ = predictor.predict_polar(geom_b, alphas_cmp, reynolds=float(re_cmp), ncrit=float(nc_cmp))

        st.pyplot(_plot_airfoil_shape(geom_a, compare_geom=geom_b))
        st.pyplot(_plot_polars(df_a, compare_df=df_b, primary_label=geom_a.name, compare_label=geom_b.name))

    with tab3:
        st.subheader("Unseen-Airfoil Generalization Benchmarks")
        test_bm = benchmarks["p3_test"]["test_benchmarks"]
        rows = []
        for model_name, m in test_bm.items():
            rows.append(
                {
                    "Model": model_name,
                    "CL RMSE": round(m["Cl"]["rmse"], 4),
                    "CL R2": round(m["Cl"]["r2"], 4),
                    "CD MAE (Counts)": round(m["Cd"]["drag_counts_mae"], 2),
                    "CD MedAE (Counts)": round(m["Cd"]["drag_counts_medae"], 2),
                    "CD MAPE (%)": round(m["Cd"]["mape_pct"], 2),
                    "CD R2": round(m["Cd"]["r2"], 4),
                    "Cm RMSE": round(m["Cm"]["rmse"], 4),
                    "Cm R2": round(m["Cm"]["r2"], 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")

        st.info(
            "All test metrics are computed on 124 completely unseen airfoil geometries (116,717 rows) "
            "after clustering 11 near-duplicate geometry pairs together to prevent leakage. "
            "Labels originate from XFOIL (Mach = 0), not wind-tunnel experiments or RANS CFD."
        )

        f1, f2 = st.columns(2)
        p_val_img = ROOT / "reports" / "figures" / "phase3_val_model_comparison.png"
        p_test_img = ROOT / "reports" / "figures" / "phase3_test_parity_and_residuals.png"
        if p_val_img.exists():
            f1.image(str(p_val_img), caption="Validation Benchmark (123 Unseen Airfoils)")
        if p_test_img.exists():
            f2.image(str(p_test_img), caption="Held-Out Test Parity & Re Breakdown (124 Unseen Airfoils)")


if __name__ == "__main__":
    main()
