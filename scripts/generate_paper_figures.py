"""Generate analytical figures (Figs. 1-5 from the paper) and measured benchmark plots."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import CostModelParams, predict_performance


def generate_analytical_figures(out_dir: Path, params: CostModelParams = CostModelParams()) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: Predicted speedup of filtering step for different image sizes (K=3)
    p_vals = [1, 2, 4, 8, 16]
    sizes = [1024, 2048, 4096, 8192]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for sz in sizes:
        sp = [predict_performance(sz, sz, 3, p, params).speedup_filter for p in p_vals]
        ax.plot(p_vals, sp, marker="o", linewidth=1.8, label=f"{sz}x{sz}")
    ax.plot(p_vals, p_vals, "k--", linewidth=1.4, label="Ideal")
    ax.set_xticks(p_vals)
    ax.set_xlabel("Number of processes (p)")
    ax.set_ylabel("Predicted speedup S(p)")
    ax.set_title("Fig 1: Predicted Speedup of Filtering Step (K = 3x3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_predicted_speedup_sizes.png")
    plt.close(fig)

    # Fig 2: Filtering-only vs End-to-end speedup for 4096x4096, K=3
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    s_filt = [predict_performance(4096, 4096, 3, p, params).speedup_filter for p in p_vals]
    s_tot = [predict_performance(4096, 4096, 3, p, params).speedup_total for p in p_vals]
    ax.plot(p_vals, s_filt, marker="o", linewidth=1.8, label="Filtering only")
    ax.plot(p_vals, s_tot, marker="s", linestyle="-.", linewidth=1.8, label="End-to-end")
    ax.plot(p_vals, p_vals, "k--", linewidth=1.4, label="Ideal")
    ax.set_xticks(p_vals)
    ax.set_xlabel("Number of processes (p)")
    ax.set_ylabel("Predicted speedup S(p)")
    ax.set_title("Fig 2: Filtering-Only vs End-to-End Speedup (4096x4096, K=3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_filtering_vs_end_to_end.png")
    plt.close(fig)

    # Fig 3: Effect of kernel size at p=8 for 4096x4096
    k_vals = [3, 5, 7, 11, 15, 21]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    sf_k = [predict_performance(4096, 4096, k, 8, params).speedup_filter for k in k_vals]
    st_k = [predict_performance(4096, 4096, k, 8, params).speedup_total for k in k_vals]
    ax.plot(k_vals, sf_k, marker="o", linewidth=1.8, label="Filtering only")
    ax.plot(k_vals, st_k, marker="s", linestyle="-.", linewidth=1.8, label="End-to-end")
    ax.axhline(8.0, color="k", linestyle="--", linewidth=1.4, label="Ideal")
    ax.set_xticks(k_vals)
    ax.set_xlabel("Kernel size K (K x K)")
    ax.set_ylabel("Predicted speedup S(p)")
    ax.set_title("Fig 3: Predicted Speedup Across Kernel Sizes (p = 8, 4096x4096)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_kernel_size_effect.png")
    plt.close(fig)

    # Fig 4: Predicted weak scaling with 512 rows of width 4096 per process
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    t_filt_w = [predict_performance(512 * p, 4096, 3, p, params).t_filter for p in p_vals]
    t_tot_w = [predict_performance(512 * p, 4096, 3, p, params).t_total for p in p_vals]
    ax.plot(p_vals, t_filt_w, marker="o", linewidth=1.8, label="Filtering only")
    ax.plot(p_vals, t_tot_w, marker="s", linestyle="-.", linewidth=1.8, label="End-to-end")
    ax.axhline(t_filt_w[0], color="k", linestyle="--", linewidth=1.4, label="Ideal (constant)")
    ax.set_xticks(p_vals)
    ax.set_xlabel("Number of processes (p)")
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("Fig 4: Predicted Weak Scaling (512 rows x 4096 cols / process)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_weak_scaling.png")
    plt.close(fig)

    # Fig 5: Phase breakdown at p=8, 4096x4096, K=3
    pred8 = predict_performance(4096, 4096, 3, 8, params)
    phases = ["Scatter", "Halo exchange", "Filtering", "Gather"]
    vals = [pred8.t_scatter, pred8.t_halo, pred8.t_comp, pred8.t_gather]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar(phases, vals, color=["#3b82f6", "#f59e0b", "#10b981", "#6366f1"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.2g}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("Fig 5: Predicted Phase Breakdown (p = 8, 4096x4096, K = 3)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_phase_breakdown.png")
    plt.close(fig)


def generate_measured_figures(summary_csv: Path, out_dir: Path) -> None:
    if not summary_csv.exists():
        return
    df = pd.read_csv(summary_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # Strong scaling plot (row mode, K=3)
    strong = df[(df["experiment"] == "strong_scaling") & (df["mode"] == "row") & (df["K"] == 3)]
    if not strong.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for (h, w), grp in strong.groupby(["H", "W"]):
            grp = grp.sort_values("p")
            axes[0].plot(grp["p"], grp["speedup_filter"], marker="o", label=f"{h}x{w} (filter)")
            axes[0].plot(grp["p"], grp["speedup_total"], marker="s", linestyle="--", label=f"{h}x{w} (end-to-end)")
            axes[1].plot(grp["p"], grp["efficiency_filter"], marker="o", label=f"{h}x{w} (filter)")
            axes[1].plot(grp["p"], grp["efficiency_total"], marker="s", linestyle="--", label=f"{h}x{w} (end-to-end)")
        p_unique = sorted(strong["p"].unique())
        axes[0].plot(p_unique, p_unique, "k:", linewidth=1.4, label="Ideal")
        axes[1].axhline(1.0, color="k", linestyle=":", linewidth=1.4, label="Ideal")
        axes[0].set_title("Measured Strong Scaling Speedup S(p)")
        axes[0].set_xlabel("Processes (p)")
        axes[0].set_ylabel("Speedup S(p)")
        axes[0].set_xticks(p_unique)
        axes[0].legend(fontsize=8)
        axes[1].set_title("Measured Parallel Efficiency E(p)")
        axes[1].set_xlabel("Processes (p)")
        axes[1].set_ylabel("Efficiency E(p)")
        axes[1].set_xticks(p_unique)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "measured_strong_scaling.png")
        plt.close(fig)

        # Karp-Flatt plot
        kf = strong[strong["p"] > 1]
        if not kf.empty:
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            for (h, w), grp in kf.groupby(["H", "W"]):
                grp = grp.sort_values("p")
                ax.plot(grp["p"], grp["karp_flatt_filter"], marker="o", label=f"{h}x{w} (filter)")
                ax.plot(grp["p"], grp["karp_flatt_total"], marker="s", linestyle="--", label=f"{h}x{w} (end-to-end)")
            ax.set_xticks(sorted(kf["p"].unique()))
            ax.set_xlabel("Number of processes (p)")
            ax.set_ylabel("Karp-Flatt serial fraction (e)")
            ax.set_title("Measured Karp-Flatt Serial Fraction vs Process Count")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / "measured_karp_flatt.png")
            plt.close(fig)

    # Measured phase breakdown for largest strong scaling image at highest p
    if not strong.empty:
        max_h = strong["H"].max()
        max_p = strong["p"].max()
        row = strong[(strong["H"] == max_h) & (strong["p"] == max_p)].iloc[0]
        phases = ["Scatter", "Halo", "Compute", "Gather"]
        vals = [row["t_scatter_mean"], row["t_halo_mean"], row["t_compute_mean"], row["t_gather_mean"]]
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        bars = ax.bar(phases, vals, color=["#3b82f6", "#f59e0b", "#10b981", "#6366f1"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v*1000:.2f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Measured mean time (s)")
        ax.set_title(f"Measured Phase Breakdown ({int(max_h)}x{int(max_h)}, K=3, p={int(max_p)})")
        fig.tight_layout()
        fig.savefig(out_dir / "measured_phase_breakdown.png")
        plt.close(fig)

    # Decomposition mode comparison (row vs overlap vs 2d)
    modes_df = df[df["experiment"] == "mode_comparison"]
    if not modes_df.empty:
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        for mode_name, grp in modes_df.groupby("mode"):
            grp = grp.sort_values("p")
            ax.plot(grp["p"], grp["speedup_filter"], marker="o", linewidth=1.8, label=f"{mode_name} (filter)")
        ax.set_xticks(sorted(modes_df["p"].unique()))
        ax.set_xlabel("Processes (p)")
        ax.set_ylabel("Speedup S(p)")
        ax.set_title("1D Row-wise vs Non-blocking Overlap vs 2D Block Decomposition")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "measured_modes_comparison.png")
        plt.close(fig)


if __name__ == "__main__":
    results_dir = ROOT / "results"
    figs_dir = results_dir / "figures"
    generate_analytical_figures(figs_dir)
    generate_measured_figures(results_dir / "summary.csv", figs_dir)
    print(f"Generated figures in {figs_dir}")
