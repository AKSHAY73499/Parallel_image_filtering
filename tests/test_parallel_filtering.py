"""Automated unit & integration tests for the parallel MPI image filtering project."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import (
    CostModelParams,
    decomposition_comparison,
    halo_width,
    kernel_footprint_table,
    load_imbalance_ratio,
    predict_performance,
    row_partition_counts,
)
from src.filters import (
    generate_synthetic_image,
    sequential_filter,
    verify_pixel_exact,
)
from src.mpi_engine import run_parallel_filter


class TestCostModel(unittest.TestCase):
    def test_table_iii_exact_counts(self):
        rows = kernel_footprint_table([3, 7, 15])
        self.assertEqual(rows[0]["Samples per output (K^2)"], 9)
        self.assertEqual(rows[0]["Halo rows per side (h)"], 1)
        self.assertEqual(rows[0]["Total halo rows (2h)"], 2)

        self.assertEqual(rows[1]["Samples per output (K^2)"], 49)
        self.assertEqual(rows[1]["Halo rows per side (h)"], 3)
        self.assertEqual(rows[1]["Total halo rows (2h)"], 6)

        self.assertEqual(rows[2]["Samples per output (K^2)"], 225)
        self.assertEqual(rows[2]["Halo rows per side (h)"], 7)
        self.assertEqual(rows[2]["Total halo rows (2h)"], 14)

    def test_paper_reported_analytical_numbers(self):
        params = CostModelParams(c=2e-9, alpha=2e-6, beta=0.2e-9)
        # Page 3: 4096x4096, K=3, p=8 -> filtering speedup ~8.00, end-to-end ~6.79
        p8 = predict_performance(4096, 4096, 3, 8, params)
        self.assertAlmostEqual(p8.speedup_filter, 8.00, places=2)
        self.assertAlmostEqual(p8.speedup_total, 6.79, places=2)
        self.assertAlmostEqual(p8.t_halo, 5.6e-6, places=6)
        self.assertAlmostEqual(p8.t_scatter, 0.0034, places=4)

        # Page 3: p=16 -> end-to-end speedup 11.79
        p16 = predict_performance(4096, 4096, 3, 16, params)
        self.assertAlmostEqual(p16.speedup_total, 11.79, places=2)

        # Page 4: K=15, p=8 -> end-to-end speedup 7.94
        k15 = predict_performance(4096, 4096, 15, 8, params)
        self.assertAlmostEqual(k15.speedup_total, 7.94, places=2)

    def test_row_partition_and_imbalance(self):
        counts = row_partition_counts(100, 3)
        self.assertEqual(counts, [34, 33, 33])
        self.assertEqual(sum(counts), 100)
        self.assertAlmostEqual(load_imbalance_ratio(100, 3), 34 / (100 / 3), places=6)
        self.assertAlmostEqual(load_imbalance_ratio(1024, 8), 1.0, places=6)

    def test_table_i_comparison(self):
        comp = decomposition_comparison(4096, 4096, 7, 16)
        self.assertEqual(comp[0]["Halo elements per process"], 2 * 3 * 4096)
        self.assertEqual(comp[1]["Neighbours"], 4)


class TestParallelEquivalence(unittest.TestCase):
    def test_row_mode_pixel_exact_all_kernels_and_borders(self):
        # Non-divisible height H=67, W=73 to exercise remainder distribution & uneven blocks
        img = generate_synthetic_image(67, 73, seed=123, pattern="geometric")
        for kernel in ("box", "gaussian", "sobel_x", "sobel_y", "sobel_mag", "sharpen"):
            for border in ("zero", "replicate"):
                for K in (3, 7):
                    seq = sequential_filter(img, K=K, kernel_name=kernel, border=border)  # type: ignore[arg-type]
                    res = run_parallel_filter(
                        img, K=K, p=4, kernel_name=kernel, border=border, mode="row"  # type: ignore[arg-type]
                    )[0]
                    assert res.output is not None
                    ok, mismatches, max_diff = verify_pixel_exact(seq, res.output)
                    self.assertTrue(
                        ok,
                        f"Mismatch for kernel={kernel}, border={border}, K={K}: {mismatches} pixels, max_diff={max_diff}",
                    )

    def test_overlap_mode_pixel_exact(self):
        img = generate_synthetic_image(123, 97, seed=7, pattern="random")
        for K in (3, 7, 15):
            for border in ("zero", "replicate"):
                seq = sequential_filter(img, K=K, kernel_name="gaussian", border=border)  # type: ignore[arg-type]
                res = run_parallel_filter(
                    img, K=K, p=4, kernel_name="gaussian", border=border, mode="overlap"  # type: ignore[arg-type]
                )[0]
                assert res.output is not None
                ok, mismatches, _ = verify_pixel_exact(seq, res.output)
                self.assertTrue(ok, f"Overlap mismatch for K={K}, border={border}: {mismatches}")

    def test_2d_block_mode_pixel_exact(self):
        img = generate_synthetic_image(111, 137, seed=99, pattern="geometric")
        for K in (3, 7):
            for border in ("zero", "replicate"):
                for kernel in ("box", "sobel_mag"):
                    seq = sequential_filter(img, K=K, kernel_name=kernel, border=border)  # type: ignore[arg-type]
                    res = run_parallel_filter(
                        img, K=K, p=4, kernel_name=kernel, border=border, mode="2d"  # type: ignore[arg-type]
                    )[0]
                    assert res.output is not None
                    ok, mismatches, max_diff = verify_pixel_exact(seq, res.output)
                    self.assertTrue(
                        ok,
                        f"2D mismatch for kernel={kernel}, K={K}, border={border}: {mismatches} pixels (max_diff={max_diff})",
                    )

    def test_minimum_rows_validation(self):
        img = generate_synthetic_image(20, 32, seed=1)
        # K=15 -> h=7. With p=4, myRows=5 < 7, so must raise ValueError per Section V-C.
        with self.assertRaises(ValueError):
            run_parallel_filter(img, K=15, p=4, mode="row")


if __name__ == "__main__":
    unittest.main(verbosity=2)
