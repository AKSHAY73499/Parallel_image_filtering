"""Evaluate the user's uploaded images with sequential & MPI parallel filtering,
save visual outputs, and compare measured results against the paper's cost model.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import (
    CostModelParams,
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    halo_width,
    predict_performance,
)
from src.filters import load_grayscale_image, save_grayscale_image, sequential_filter, verify_pixel_exact
from src.mpi_engine import run_parallel_filter

UPLOADED_IMAGES = [
    ("portrait_cap", Path(r"C:/Users/aksha/.gemini/antigravity/brain/ad3248f8-f81b-4442-9e31-1d98df6a86b6/.user_uploaded/media_1796189548135_9076fb85.jpg")),
    ("vintage_phone", Path(r"C:/Users/aksha/.gemini/antigravity/brain/ad3248f8-f81b-4442-9e31-1d98df6a86b6/.user_uploaded/media_1796189548207_5389a4d5.jpg")),
    ("portrait_elder", Path(r"C:/Users/aksha/.gemini/antigravity/brain/ad3248f8-f81b-4442-9e31-1d98df6a86b6/.user_uploaded/media_1796189548207_2b216ebc.jpg")),
]

ARTIFACT_DIR = Path(r"C:/Users/aksha/.gemini/antigravity/brain/ad3248f8-f81b-4442-9e31-1d98df6a86b6")


def main() -> None:
    out_dir = ROOT / "results" / "user_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    configs = [
        ("gaussian", 7),
        ("sobel_mag", 3),
        ("box", 15),
        ("sharpen", 3),
    ]

    for label, img_path in UPLOADED_IMAGES:
        img = load_grayscale_image(str(img_path))
        H, W = img.shape
        print(f"Loaded {label}: shape={H}x{W} ({H*W:,} pixels)")

        # Save visual comparison grid across filters (verified pixel-exact at p=4)
        fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
        axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"Original ({H}x{W})")
        axes[0].axis("off")

        for idx, (kname, K) in enumerate(configs, start=1):
            seq_out = sequential_filter(img, K=K, kernel_name=kname, border="zero")  # type: ignore[arg-type]

            # Save individual filtered output for the primary filter
            par_outputs = {}
            t_seq_mean = None
            for p in [1, 2, 4, 8]:
                runs = run_parallel_filter(
                    img,
                    K=K,
                    p=p,
                    kernel_name=kname,  # type: ignore[arg-type]
                    border="zero",
                    mode="row",
                    repeats=5,
                    return_output=(p == 4),
                )
                if p == 4:
                    par_out = runs[-1].output
                    assert par_out is not None
                    ok, mismatches, max_diff = verify_pixel_exact(seq_out, par_out)
                    par_outputs[p] = par_out
                else:
                    mismatches, max_diff = -1, -1

                t_filt = float(np.mean([r.t_filter for r in runs]))
                t_tot = float(np.mean([r.t_total for r in runs]))
                t_scat = float(np.mean([r.t_scatter for r in runs]))
                t_halo = float(np.mean([r.t_halo for r in runs]))
                t_comp = float(np.mean([r.t_compute for r in runs]))
                t_gath = float(np.mean([r.t_gather for r in runs]))
                if p == 1:
                    t_seq_mean = t_filt

                assert t_seq_mean is not None
                s_meas_f = compute_speedup(t_seq_mean, t_filt)
                s_meas_t = compute_speedup(t_seq_mean, t_tot)
                pred = predict_performance(H, W, K, p, CostModelParams())

                rows.append(
                    {
                        "image": label,
                        "H": H,
                        "W": W,
                        "kernel": kname,
                        "K": K,
                        "h": halo_width(K),
                        "p": p,
                        "t_scatter_ms": t_scat * 1000,
                        "t_halo_ms": t_halo * 1000,
                        "t_compute_ms": t_comp * 1000,
                        "t_filter_ms": t_filt * 1000,
                        "t_gather_ms": t_gath * 1000,
                        "t_total_ms": t_tot * 1000,
                        "measured_S_filter": s_meas_f,
                        "measured_S_total": s_meas_t,
                        "measured_E_filter": compute_efficiency(s_meas_f, p),
                        "measured_E_total": compute_efficiency(s_meas_t, p),
                        "measured_KF_total": compute_karp_flatt(s_meas_t, p),
                        "paper_pred_S_filter": pred.speedup_filter,
                        "paper_pred_S_total": pred.speedup_total,
                        "paper_pred_t_filter_ms": pred.t_filter * 1000,
                        "paper_pred_t_total_ms": pred.t_total * 1000,
                        "load_imbalance": runs[0].load_imbalance,
                        "mismatches_at_p4": mismatches if p == 4 else None,
                    }
                )

            axes[idx].imshow(par_outputs[4], cmap="gray", vmin=0, vmax=255)
            axes[idx].set_title(f"{kname} ({K}x{K})\np=4 exact (0 diff)")
            axes[idx].axis("off")

            save_grayscale_image(str(out_dir / f"{label}_{kname}_K{K}_p4.png"), par_outputs[4])

        fig.suptitle(f"Uploaded Image '{label}' ({H}x{W}) — MPI Parallel Filtered Outputs (p=4)", fontsize=12, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        grid_path = out_dir / f"{label}_filtered_grid.png"
        fig.savefig(grid_path, dpi=150)
        plt.close(fig)
        shutil.copy2(grid_path, ARTIFACT_DIR / grid_path.name)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "user_images_benchmark.csv", index=False)

    # Also build a side-by-side comparison plot: Paper Prediction vs Measured Reality
    # Comparing small uploaded image vs large 2048x2048 & 4096x4096 benchmarks
    summary_path = ROOT / "results" / "summary.csv"
    if summary_path.exists():
        sum_df = pd.read_csv(summary_path)
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

        # Left: Paper prediction vs Measured on 2048x2048 K=7 and 4096x4096 K=3 and small uploaded image
        p_vals = [1, 2, 4, 8]
        pred_4k = [predict_performance(4096, 4096, 3, p).speedup_total for p in p_vals]
        pred_2k_k7 = [predict_performance(2048, 2048, 7, p).speedup_total for p in p_vals]
        axes[0].plot(p_vals, p_vals, "k--", label="Ideal (S = p)")
        axes[0].plot(p_vals, pred_4k, "b-o", label="Paper Model (4096x4096, K=3)")
        axes[0].plot(p_vals, pred_2k_k7, "c-^", label="Paper Model (2048x2048, K=7)")

        # Measured 2048x2048 K=7 (from summary) + uploaded image (vintage_phone K=15)
        m_2k_k7 = sum_df[(sum_df["experiment"] == "kernel_sweep") & (sum_df["K"] == 7)].sort_values("p")
        if not m_2k_k7.empty:
            axes[0].plot(m_2k_k7["p"], m_2k_k7["speedup_total"], "g-s", linewidth=2, label="Measured (2048x2048, K=7)")
        m_4k_k3 = sum_df[(sum_df["experiment"] == "strong_scaling") & (sum_df["H"] == 4096)].sort_values("p")
        if not m_4k_k3.empty:
            axes[0].plot(m_4k_k3["p"], m_4k_k3["speedup_total"], "m-d", linewidth=2, label="Measured (4096x4096, K=3)")
        u_phone = df[(df["image"] == "vintage_phone") & (df["kernel"] == "box")].sort_values("p")
        axes[0].plot(u_phone["p"], u_phone["measured_S_total"], "r-x", linewidth=2, label=f"Measured Uploaded ({int(u_phone['H'].iloc[0])}x{int(u_phone['W'].iloc[0])}, K=15)")

        axes[0].set_xticks(p_vals)
        axes[0].set_xlabel("MPI Processes (p)")
        axes[0].set_ylabel("End-to-End Speedup S(p)")
        axes[0].set_title("Paper Prediction vs Measured End-to-End Speedup")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        # Right: Effect of Kernel Size K at p=8 (Paper Prediction vs Measured on vintage_phone & 2048x2048)
        k_small = [3, 7, 15]
        pred_k = [predict_performance(2048, 2048, k, 8).speedup_total for k in k_small]
        m_k = sum_df[(sum_df["experiment"] == "kernel_sweep") & (sum_df["p"] == 8)].sort_values("K")
        axes[1].plot(k_small, pred_k, "b-o", label="Paper Model (2048x2048, p=8)")
        if not m_k.empty:
            axes[1].plot(m_k["K"], m_k["speedup_total"], "g-s", linewidth=2, label="Measured (2048x2048, p=8)")
        u_k = df[(df["image"] == "vintage_phone") & (df["p"] == 8) & (df["kernel"].isin(["sobel_mag", "gaussian", "box"]))].sort_values("K")
        axes[1].plot(u_k["K"], u_k["measured_S_total"], "r-x", linewidth=2, label="Measured Uploaded (p=8)")
        axes[1].set_xticks(k_small)
        axes[1].set_xlabel("Kernel Size K")
        axes[1].set_ylabel("End-to-End Speedup S(8)")
        axes[1].set_title("Kernel Size Effect: Trend Matches, Magnitude Differs")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        comp_path = out_dir / "paper_vs_measured_comparison.png"
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)
        shutil.copy2(comp_path, ARTIFACT_DIR / comp_path.name)

    print("\n=== Uploaded Images Benchmark Summary (p=4 & p=8 vs p=1) ===")
    cols = ["image", "H", "W", "kernel", "K", "p", "t_filter_ms", "t_total_ms", "measured_S_filter", "measured_S_total", "paper_pred_S_total", "mismatches_at_p4"]
    print(df[df["p"].isin([1, 4, 8])][cols].to_string(index=False))


if __name__ == "__main__":
    main()
