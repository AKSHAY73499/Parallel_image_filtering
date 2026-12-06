"""Interactive Streamlit Dashboard for:
'Performance Evaluation of Parallel Image Filtering Using MPI'.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import (
    CostModelParams,
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    decomposition_comparison,
    halo_width,
    kernel_footprint_table,
    predict_performance,
    row_partition_counts,
)
from src.filters import (
    generate_synthetic_image,
    sequential_filter,
    verify_pixel_exact,
)
from src.mpi_engine import choose_2d_grid, run_parallel_filter

st.set_page_config(
    page_title="MPI Parallel Image Filtering",
    page_icon="🖼️",
    layout="wide",
)


def _draw_decomposition_overlay(img: np.ndarray, p: int, h: int, mode: str) -> np.ndarray:
    """Render an RGB visualization of rank boundaries and halo bands on the input image."""
    rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
    H, W = img.shape
    palette = np.array(
        [
            [59, 130, 246],
            [16, 185, 129],
            [245, 158, 11],
            [239, 68, 68],
            [139, 92, 246],
            [236, 72, 153],
            [20, 184, 166],
            [249, 115, 22],
        ],
        dtype=np.float32,
    )
    if mode in ("row", "overlap"):
        counts = row_partition_counts(H, p)
        y = 0
        for r, cnt in enumerate(counts):
            color = palette[r % len(palette)]
            rgb[y : y + cnt, :] = 0.80 * rgb[y : y + cnt, :] + 0.20 * color
            # Highlight top/bottom halo exchange borders in bright cyan/yellow
            if y > 0:
                b0 = max(0, y - 2)
                b1 = min(H, y + 2)
                rgb[b0:b1, :] = [255, 255, 0]
            y += cnt
    else:
        Pr, Pc = choose_2d_grid(p, H, W)
        rcounts = row_partition_counts(H, Pr)
        ccounts = row_partition_counts(W, Pc)
        y = 0
        for gr, rh in enumerate(rcounts):
            x = 0
            for gc, cw in enumerate(ccounts):
                r = gr * Pc + gc
                color = palette[r % len(palette)]
                rgb[y : y + rh, x : x + cw] = 0.80 * rgb[y : y + rh, x : x + cw] + 0.20 * color
                if x > 0:
                    rgb[y : y + rh, max(0, x - 2) : min(W, x + 2)] = [255, 255, 0]
                x += cw
            if y > 0:
                rgb[max(0, y - 2) : min(H, y + 2), :] = [255, 255, 0]
            y += rh
    return np.clip(rgb, 0, 255).astype(np.uint8)


st.title("Parallel Image Filtering Using MPI")
st.caption(
    "Implementation, Verification, Analytical Cost Modeling & Empirical Benchmarking "
    "based on *Performance Evaluation of Parallel Image Filtering Using MPI*."
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Interactive Parallel Filter & Halo Visualizer",
        "2. Analytical Cost Model (Paper Figs. 1–5)",
        "3. Empirical Benchmarks & Scaling",
    ]
)

with tab1:
    col_cfg, col_main = st.columns([1, 2.6])
    with col_cfg:
        st.subheader("Configuration")
        source = st.radio("Input source", ["Sample Demo Image", "Upload Image", "Synthetic Pattern"])
        sample_dir = ROOT / "sample_images"
        sample_files = sorted(sample_dir.glob("*.png")) if sample_dir.exists() else []
        if source == "Sample Demo Image" and sample_files:
            chosen_sample = st.selectbox(
                "Choose test image (from sample_images/)",
                sample_files,
                format_func=lambda p: p.name,
            )
            pil_img = Image.open(chosen_sample).convert("L")
            img_arr = np.ascontiguousarray(np.array(pil_img, dtype=np.uint8))
        elif source == "Upload Image":
            uploaded = st.file_uploader("Upload grayscale/RGB image", type=["png", "jpg", "jpeg", "bmp", "pgm", "tif"])
            if uploaded is not None:
                pil_img = Image.open(uploaded).convert("L")
                img_arr = np.ascontiguousarray(np.array(pil_img, dtype=np.uint8))
            else:
                img_arr = generate_synthetic_image(512, 512, seed=42, pattern="geometric")
        else:
            pattern = st.selectbox("Synthetic pattern", ["geometric", "checkerboard", "random"])
            dim = st.selectbox("Image dimensions (H x W)", [256, 512, 1024, 2048], index=1)
            img_arr = generate_synthetic_image(dim, dim, seed=42, pattern=pattern)

        kernel_name = st.selectbox(
            "Spatial kernel",
            ["gaussian", "box", "sobel_mag", "sobel_x", "sobel_y", "sharpen"],
        )
        K = st.select_slider("Kernel size K x K", options=[3, 5, 7, 11, 15], value=7)
        border = st.selectbox("Global boundary rule", ["zero", "replicate"])
        mode = st.selectbox(
            "Decomposition & communication",
            ["row", "overlap", "2d"],
            format_func=lambda m: {
                "row": "1D Row-wise + Blocking Sendrecv (Paper)",
                "overlap": "1D Row-wise + Non-blocking Isend/Irecv Overlap",
                "2d": "2D Block Grid + 4-Neighbour Halo Exchange",
            }[m],
        )
        p = st.select_slider("MPI process count (p)", options=[1, 2, 4, 8], value=4)
        run_btn = st.button("Run Sequential + Parallel Filter", type="primary", use_container_width=True)

    with col_main:
        H, W = img_arr.shape
        h = halo_width(K)
        st.info(
            f"**Workload:** {H} x {W} 8-bit grayscale | **Kernel:** {kernel_name} ({K}x{K}, "
            f"$K^2={K*K}$ ops/px, halo $h={h}$ rows/side) | **Ranks:** $p={p}$"
        )

        if run_btn:
            with st.spinner(f"Executing sequential baseline & {p}-rank MPI parallel filter..."):
                t_s0 = time.perf_counter()
                seq_out = sequential_filter(img_arr, K, kernel_name=kernel_name, border=border)  # type: ignore[arg-type]
                t_seq = time.perf_counter() - t_s0

                res = run_parallel_filter(
                    img_arr,
                    K=K,
                    p=p,
                    kernel_name=kernel_name,  # type: ignore[arg-type]
                    border=border,  # type: ignore[arg-type]
                    mode=mode,  # type: ignore[arg-type]
                    repeats=1,
                    return_output=True,
                )[0]
                assert res.output is not None
                exact, mismatches, max_diff = verify_pixel_exact(seq_out, res.output)

            if exact:
                st.success(f"Pixel-by-pixel verification PASSED: 0 mismatched pixels out of {H*W:,} (max diff = 0).")
            else:
                st.error(f"Verification mismatch: {mismatches} pixels differ (max diff = {max_diff}).")

            m1, m2, m3, m4, m5 = st.columns(5)
            s_filt = compute_speedup(t_seq, res.t_filter)
            s_tot = compute_speedup(t_seq, res.t_total)
            m1.metric("Sequential Time", f"{t_seq*1000:.2f} ms")
            m2.metric("Filtering Time (p)", f"{res.t_filter*1000:.2f} ms", f"S={s_filt:.2f}x")
            m3.metric("End-to-End Time (p)", f"{res.t_total*1000:.2f} ms", f"S={s_tot:.2f}x")
            m4.metric("Filter Efficiency", f"{compute_efficiency(s_filt, p)*100:.1f}%")
            m5.metric("Load Imbalance I", f"{res.load_imbalance:.4f}")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(img_arr, caption="Original Grayscale Input", use_container_width=True)
            with c2:
                overlay = _draw_decomposition_overlay(img_arr, p, h, mode)
                st.image(overlay, caption=f"Domain Decomposition ({mode}, p={p})", use_container_width=True)
            with c3:
                st.image(res.output, caption=f"Filtered Output ({kernel_name}, {K}x{K})", use_container_width=True)

            # Phase timing breakdown chart
            phase_df = pd.DataFrame(
                {
                    "Phase": ["Scatter", "Halo Exchange", "Local Compute", "Gather"],
                    "Time (ms)": [
                        res.t_scatter * 1000,
                        res.t_halo * 1000,
                        res.t_compute * 1000,
                        res.t_gather * 1000,
                    ],
                }
            )
            st.bar_chart(phase_df.set_index("Phase"))
        else:
            overlay = _draw_decomposition_overlay(img_arr, p, h, mode)
            c1, c2 = st.columns(2)
            c1.image(img_arr, caption="Input Image Preview", use_container_width=True)
            c2.image(overlay, caption=f"Planned Partition Overlay ({mode}, p={p})", use_container_width=True)

with tab2:
    st.subheader("Hockney Analytical Cost Model (Equations 1–10)")
    p1, p2, p3 = st.columns(3)
    c_ns = p1.slider("c (ns per multiply-add)", 0.5, 10.0, 2.0, 0.5)
    alpha_us = p2.slider("alpha (us startup latency)", 0.5, 20.0, 2.0, 0.5)
    beta_ns = p3.slider("beta (ns per byte transfer)", 0.05, 2.0, 0.2, 0.05)
    params = CostModelParams(c=c_ns * 1e-9, alpha=alpha_us * 1e-6, beta=beta_ns * 1e-9)

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("**Table III: Exact Kernel Footprint & Row Halo Requirements**")
        st.dataframe(pd.DataFrame(kernel_footprint_table([3, 5, 7, 11, 15])), use_container_width=True, hide_index=True)
    with col_t2:
        st.markdown("**Table I: Row-wise (1D) vs 2D Block Halo Comparison (4096x4096, K=7, p=16)**")
        st.dataframe(pd.DataFrame(decomposition_comparison(4096, 4096, 7, 16)), use_container_width=True, hide_index=True)

    # Interactive plots matching Figs 1-5
    p_vals = [1, 2, 4, 8, 16]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for sz in [1024, 2048, 4096, 8192]:
        axes[0].plot(p_vals, [predict_performance(sz, sz, 3, pp, params).speedup_filter for pp in p_vals], marker="o", label=f"{sz}x{sz}")
    axes[0].plot(p_vals, p_vals, "k--", label="Ideal")
    axes[0].set_title("Fig 1: Filtering Speedup (K=3)")
    axes[0].set_xlabel("p")
    axes[0].set_ylabel("Speedup S(p)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(p_vals, [predict_performance(4096, 4096, 3, pp, params).speedup_filter for pp in p_vals], marker="o", label="Filtering only")
    axes[1].plot(p_vals, [predict_performance(4096, 4096, 3, pp, params).speedup_total for pp in p_vals], marker="s", linestyle="-.", label="End-to-end")
    axes[1].plot(p_vals, p_vals, "k--", label="Ideal")
    axes[1].set_title("Fig 2: Filtering vs End-to-End (4096x4096)")
    axes[1].set_xlabel("p")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    k_vals = [3, 5, 7, 11, 15, 21]
    axes[2].plot(k_vals, [predict_performance(4096, 4096, kk, 8, params).speedup_filter for kk in k_vals], marker="o", label="Filtering only")
    axes[2].plot(k_vals, [predict_performance(4096, 4096, kk, 8, params).speedup_total for kk in k_vals], marker="s", linestyle="-.", label="End-to-end")
    axes[2].axhline(8.0, color="k", linestyle="--", label="Ideal")
    axes[2].set_title("Fig 3: Kernel Size Effect (p=8)")
    axes[2].set_xlabel("Kernel K")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

with tab3:
    summary_path = ROOT / "results" / "summary.csv"
    sys_path = ROOT / "results" / "system_info.csv"
    if not summary_path.exists():
        st.warning("No benchmark results found yet. Run `python scripts/run_benchmarks.py` first.")
    else:
        if sys_path.exists():
            st.markdown("**Documented Execution System (Section V-D)**")
            st.dataframe(pd.read_csv(sys_path), use_container_width=True, hide_index=True)

        summary_df = pd.read_csv(summary_path)
        exp_choice = st.selectbox("Experiment", summary_df["experiment"].unique())
        sub = summary_df[summary_df["experiment"] == exp_choice]
        st.dataframe(sub, use_container_width=True, hide_index=True)

        fig_dir = ROOT / "results" / "figures"
        imgs = sorted(fig_dir.glob("measured_*.png"))
        if imgs:
            cols = st.columns(2)
            for idx, img_p in enumerate(imgs):
                cols[idx % 2].image(str(img_p), caption=img_p.stem.replace("_", " ").title(), use_container_width=True)
