"""Analytical cost model and scalability metrics from the research paper:
'Performance Evaluation of Parallel Image Filtering Using MPI'.

Implements Equations (1)-(10) and Tables I-III:
- Hockney latency-bandwidth communication model
- Row-wise 1D and 2D block decomposition analytical estimates
- Strong scaling, weak scaling, isoefficiency, Karp-Flatt serial fraction, load imbalance
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CostModelParams:
    """Hardware/network parameters for the Hockney analytical cost model.

    Defaults match Section III-F of the paper:
    - c = 2 ns per multiply-and-add operation
    - alpha = 2 us message start-up latency
    - beta = 0.2 ns per byte (~5 GB/s bandwidth)
    """

    c: float = 2e-9
    alpha: float = 2e-6
    beta: float = 0.2e-9


@dataclass(frozen=True)
class PredictedTimes:
    """Predicted execution time breakdown and scalability metrics."""

    H: int
    W: int
    K: int
    p: int
    h: int
    t_seq: float
    t_comp: float
    t_halo: float
    t_scatter: float
    t_gather: float
    t_filter: float
    t_total: float
    speedup_filter: float
    speedup_total: float
    efficiency_filter: float
    efficiency_total: float
    karp_flatt_filter: float | None
    karp_flatt_total: float | None
    load_imbalance: float
    overhead_filter: float
    overhead_total: float


def halo_width(K: int) -> int:
    """Return halo rows per side h = (K - 1) / 2 for an odd kernel size K."""
    if K < 1 or K % 2 == 0:
        raise ValueError(f"Kernel size K must be a positive odd integer, got {K}")
    return (K - 1) // 2


def row_partition_counts(H: int, p: int) -> List[int]:
    """Compute row count per rank for contiguous row-wise decomposition."""
    if H < 1 or p < 1:
        raise ValueError(f"H and p must be >= 1, got H={H}, p={p}")
    base, rem = divmod(H, p)
    return [base + (1 if r < rem else 0) for r in range(p)]


def load_imbalance_ratio(H: int, p: int) -> float:
    """Equation (10): I = largest block of rows / (H / p)."""
    counts = row_partition_counts(H, p)
    return max(counts) / (H / p)


def compute_speedup(t_seq: float, t_p: float) -> float:
    """Equation (8a): S(p) = T_s / T_p."""
    return t_seq / t_p if t_p > 0 else 0.0


def compute_efficiency(speedup: float, p: int) -> float:
    """Equation (8b): E(p) = S(p) / p."""
    return speedup / p if p > 0 else 0.0


def compute_karp_flatt(speedup: float, p: int) -> float | None:
    """Equation (9): e = (1/S(p) - 1/p) / (1 - 1/p), defined for p > 1."""
    if p <= 1 or speedup <= 0:
        return None
    return ((1.0 / speedup) - (1.0 / p)) / (1.0 - (1.0 / p))


def predict_performance(
    H: int,
    W: int,
    K: int,
    p: int,
    params: CostModelParams = CostModelParams(),
) -> PredictedTimes:
    """Evaluate Equations (1)-(10) for row-wise MPI filtering."""
    h = halo_width(K)
    t_seq = params.c * H * W * (K * K)

    if p == 1:
        t_comp = t_seq
        t_halo = 0.0
        t_scatter = 0.0
        t_gather = 0.0
    else:
        t_comp = params.c * (H / p) * W * (K * K)
        # Equation (6): 2 * (alpha + beta * h * W) when exchanging with up and down
        t_halo = 2.0 * (params.alpha + params.beta * h * W) if h > 0 else 0.0
        # Equation (7): tree-based scatter + gather = 2 * (alpha * log2(p) + beta * H * W)
        t_single_collective = params.alpha * math.log2(p) + params.beta * H * W
        t_scatter = t_single_collective
        t_gather = t_single_collective

    t_filter = t_comp + t_halo
    t_total = t_filter + t_scatter + t_gather

    s_filter = compute_speedup(t_seq, t_filter)
    s_total = compute_speedup(t_seq, t_total)
    e_filter = compute_efficiency(s_filter, p)
    e_total = compute_efficiency(s_total, p)

    return PredictedTimes(
        H=H,
        W=W,
        K=K,
        p=p,
        h=h,
        t_seq=t_seq,
        t_comp=t_comp,
        t_halo=t_halo,
        t_scatter=t_scatter,
        t_gather=t_gather,
        t_filter=t_filter,
        t_total=t_total,
        speedup_filter=s_filter,
        speedup_total=s_total,
        efficiency_filter=e_filter,
        efficiency_total=e_total,
        karp_flatt_filter=compute_karp_flatt(s_filter, p),
        karp_flatt_total=compute_karp_flatt(s_total, p),
        load_imbalance=load_imbalance_ratio(H, p),
        overhead_filter=p * t_filter - t_seq,
        overhead_total=p * t_total - t_seq,
    )


def kernel_footprint_table(kernel_sizes: List[int] | None = None) -> List[Dict[str, int | str]]:
    """Reproduce Table III: Exact kernel footprint and row halo requirements."""
    if kernel_sizes is None:
        kernel_sizes = [3, 7, 15]
    rows = []
    for k in kernel_sizes:
        h = halo_width(k)
        rows.append(
            {
                "Kernel": f"{k} x {k}",
                "K": k,
                "Samples per output (K^2)": k * k,
                "Halo rows per side (h)": h,
                "Total halo rows (2h)": 2 * h,
            }
        )
    return rows


def decomposition_comparison(H: int, W: int, K: int, p: int) -> List[Dict[str, object]]:
    """Reproduce Table I comparison numerically for given (H, W, K, p)."""
    h = halo_width(K)
    halo_1d = 2 * h * W
    halo_2d = 4.0 * h * math.sqrt((H * W) / p)
    return [
        {
            "Method": "Row-wise (1D)",
            "Halo elements per process": halo_1d,
            "Neighbours": 2,
            "Simplicity": "Simple, rows are contiguous",
        },
        {
            "Method": "2D blocks",
            "Halo elements per process": round(halo_2d, 1),
            "Neighbours": 4,
            "Simplicity": "More complex, needs derived datatypes",
        },
    ]
