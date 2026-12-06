"""Reproducible benchmark suite matching Section V-D & V-E of the paper.

Runs:
1. Strong scaling across image sizes and process counts p in {1, 2, 4, 8}
2. Kernel size sweep K in {3, 7, 15}
3. Weak scaling (fixed rows per process)
4. Decomposition comparison: 1D row-wise vs non-blocking overlap vs 2D blocks
5. Pixel-by-pixel verification against the sequential baseline

Saves raw per-run timings to results/benchmarks.csv and aggregated metrics
(S(p), E(p), Karp-Flatt e, load imbalance I) to results/summary.csv.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import (
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    halo_width,
)
from src.filters import generate_synthetic_image, sequential_filter, verify_pixel_exact
from src.mpi_engine import DecompMode, run_parallel_filter
from scripts.generate_paper_figures import generate_analytical_figures, generate_measured_figures


def record_runs(
    experiment: str,
    H: int,
    W: int,
    K: int,
    p: int,
    mode: DecompMode,
    kernel_name: str,
    repeats: int,
    seed: int = 42,
    verify: bool = False,
) -> List[Dict[str, object]]:
    img = generate_synthetic_image(H, W, seed=seed, pattern="random")
    runs = run_parallel_filter(
        image=img,
        K=K,
        p=p,
        kernel_name=kernel_name,  # type: ignore[arg-type]
        border="zero",
        mode=mode,
        repeats=repeats,
        return_output=verify,
    )
    mismatches = -1
    if verify:
        seq = sequential_filter(img, K, kernel_name=kernel_name, border="zero")  # type: ignore[arg-type]
        last_out = runs[-1].output
        assert last_out is not None
        ok, mismatches, _ = verify_pixel_exact(seq, last_out)
        if not ok:
            raise RuntimeError(
                f"Pixel verification failed for {experiment} (H={H}, W={W}, K={K}, p={p}, mode={mode}): {mismatches} mismatches"
            )

    rows: List[Dict[str, object]] = []
    for run_idx, r in enumerate(runs, start=1):
        rows.append(
            {
                "experiment": experiment,
                "H": r.H,
                "W": r.W,
                "K": r.K,
                "h": halo_width(r.K),
                "p": r.p,
                "run": run_idx,
                "mode": r.mode,
                "kernel": r.kernel_name,
                "border": r.border,
                "t_scatter": r.t_scatter,
                "t_halo": r.t_halo,
                "t_compute": r.t_compute,
                "t_filter": r.t_filter,
                "t_gather": r.t_gather,
                "t_total": r.t_total,
                "load_imbalance": r.load_imbalance,
                "mismatches": mismatches,
            }
        )
    return rows


def summarize_benchmarks(raw_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["experiment", "H", "W", "K", "h", "p", "mode", "kernel", "border"]
    agg = (
        raw_df.groupby(group_cols, as_index=False)
        .agg(
            runs=("run", "count"),
            t_scatter_mean=("t_scatter", "mean"),
            t_halo_mean=("t_halo", "mean"),
            t_compute_mean=("t_compute", "mean"),
            t_filter_mean=("t_filter", "mean"),
            t_filter_std=("t_filter", "std"),
            t_gather_mean=("t_gather", "mean"),
            t_total_mean=("t_total", "mean"),
            t_total_std=("t_total", "std"),
            load_imbalance=("load_imbalance", "mean"),
        )
        .fillna(0.0)
    )

    # Match each configuration with its p=1 sequential baseline (same H, W, K, kernel, border)
    baselines = agg[agg["p"] == 1][
        ["H", "W", "K", "kernel", "border", "t_filter_mean", "t_total_mean"]
    ].drop_duplicates(subset=["H", "W", "K", "kernel", "border"])
    baselines = baselines.rename(
        columns={"t_filter_mean": "t_seq_filter", "t_total_mean": "t_seq_total"}
    )

    merged = agg.merge(baselines, on=["H", "W", "K", "kernel", "border"], how="left")
    merged["speedup_filter"] = merged.apply(
        lambda r: compute_speedup(r["t_seq_filter"], r["t_filter_mean"])
        if pd.notna(r["t_seq_filter"])
        else None,
        axis=1,
    )
    merged["speedup_total"] = merged.apply(
        lambda r: compute_speedup(r["t_seq_total"], r["t_total_mean"])
        if pd.notna(r["t_seq_total"])
        else None,
        axis=1,
    )
    merged["efficiency_filter"] = merged.apply(
        lambda r: compute_efficiency(r["speedup_filter"], int(r["p"]))
        if pd.notna(r["speedup_filter"])
        else None,
        axis=1,
    )
    merged["efficiency_total"] = merged.apply(
        lambda r: compute_efficiency(r["speedup_total"], int(r["p"]))
        if pd.notna(r["speedup_total"])
        else None,
        axis=1,
    )
    merged["karp_flatt_filter"] = merged.apply(
        lambda r: compute_karp_flatt(r["speedup_filter"], int(r["p"]))
        if pd.notna(r["speedup_filter"])
        else None,
        axis=1,
    )
    merged["karp_flatt_total"] = merged.apply(
        lambda r: compute_karp_flatt(r["speedup_total"], int(r["p"]))
        if pd.notna(r["speedup_total"])
        else None,
        axis=1,
    )
    return merged.sort_values(["experiment", "H", "W", "K", "mode", "p"]).reset_index(drop=True)


def run_suite(repeats: int = 3, quick: bool = False) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []
    p_list = [1, 2, 4, 8]

    # 1. Strong scaling (Section V-D Table II)
    strong_sizes = [1024, 2048] if quick else [1024, 2048, 4096]
    for sz in strong_sizes:
        for p in p_list:
            print(f"[Strong Scaling] {sz}x{sz}, K=3, p={p} ...")
            all_rows.extend(
                record_runs(
                    "strong_scaling", sz, sz, 3, p, "row", "gaussian", repeats, verify=(p == 4)
                )
            )

    # 2. Kernel size sweep (Table III & Fig 3)
    k_sz = 1024 if quick else 2048
    for K in [3, 7, 15]:
        for p in [1, 4, 8]:
            print(f"[Kernel Sweep] {k_sz}x{k_sz}, K={K}, p={p} ...")
            all_rows.extend(
                record_runs(
                    "kernel_sweep", k_sz, k_sz, K, p, "row", "gaussian", repeats, verify=(p == 4)
                )
            )

    # 3. Weak scaling (Fig 4: fixed rows per process)
    rows_per_proc = 256 if quick else 512
    weak_w = 1024 if quick else 2048
    for p in p_list:
        H = rows_per_proc * p
        print(f"[Weak Scaling] {H}x{weak_w} ({rows_per_proc} rows/proc), K=3, p={p} ...")
        all_rows.extend(
            record_runs("weak_scaling", H, weak_w, 3, p, "row", "box", repeats, verify=(p == 2))
        )

    # 4. Decomposition mode comparison (Table I & Section VII Future Work)
    m_sz = 1024 if quick else 2048
    for p in [1, 2, 4, 8]:
        for mode in ("row", "overlap", "2d"):
            if p == 1 and mode != "row":
                continue
            print(f"[Mode Comparison] {m_sz}x{m_sz}, K=7, p={p}, mode={mode} ...")
            all_rows.extend(
                record_runs(
                    "mode_comparison", m_sz, m_sz, 7, p, mode, "sobel_mag", repeats, verify=(p == 4)  # type: ignore[arg-type]
                )
            )

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(results_dir / "benchmarks.csv", index=False)

    summary_df = summarize_benchmarks(raw_df)
    summary_df.to_csv(results_dir / "summary.csv", index=False)

    # Write system metadata (Section V-D reproducibility requirement)
    sys_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "repeats_per_config": repeats,
    }
    pd.DataFrame([sys_info]).to_csv(results_dir / "system_info.csv", index=False)

    generate_analytical_figures(results_dir / "figures")
    generate_measured_figures(results_dir / "summary.csv", results_dir / "figures")
    print(f"\nBenchmarks complete! Saved raw, summary, and figures under {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MPI parallel image filtering benchmarks")
    parser.add_argument("--repeats", type=int, default=3, help="Timed runs per configuration")
    parser.add_argument("--quick", action="store_true", help="Run smaller sizes for quick check")
    args = parser.parse_args()
    run_suite(repeats=args.repeats, quick=args.quick)
