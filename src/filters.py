"""Spatial convolution kernels, image I/O, seeded image generation, and sequential baseline."""

from __future__ import annotations

import math
from typing import Literal, Tuple

import cv2
import numpy as np
from PIL import Image

from src.cost_model import halo_width

# Ensure each worker process executes single-threaded native loops so
# multi-process MPI scaling reflects true per-rank parallelism.
cv2.setNumThreads(1)

KernelName = Literal["box", "gaussian", "sobel_x", "sobel_y", "sobel_mag", "sharpen"]
BorderMode = Literal["zero", "replicate"]


def build_kernel(name: KernelName, K: int) -> np.ndarray:
    """Construct a K x K float64 convolution/correlation kernel for odd K >= 3."""
    if K < 3 or K % 2 == 0:
        raise ValueError(f"Kernel size K must be an odd integer >= 3, got {K}")
    h = halo_width(K)

    if name == "box":
        return np.full((K, K), 1.0 / (K * K), dtype=np.float64)

    if name == "gaussian":
        sigma = max(0.8, 0.3 * ((K - 1) * 0.5 - 1.0) + 0.8)
        ax = np.arange(-h, h + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        g = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        g /= np.sum(g)
        return g

    if name in ("sobel_x", "sobel_y"):
        # Standard 3x3 Sobel or generalized separable Gaussian-derivative Sobel for K > 3
        if K == 3:
            gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        else:
            # Smooth in y with binomial/Gaussian weights, differentiate in x
            ax = np.arange(-h, h + 1, dtype=np.float64)
            sigma = max(0.8, K / 4.0)
            smooth = np.exp(-(ax * ax) / (2.0 * sigma * sigma))
            smooth /= np.sum(smooth)
            deriv = -ax / (sigma * sigma) * np.exp(-(ax * ax) / (2.0 * sigma * sigma))
            # Normalize derivative so positive side sums to 2.0 (matching 3x3 scale roughly)
            pos_sum = np.sum(np.abs(deriv)) / 2.0
            if pos_sum > 0:
                deriv = deriv * (2.0 / pos_sum)
            gx = np.outer(smooth, deriv)
        return gx if name == "sobel_x" else gx.T

    if name == "sharpen":
        # Identity minus smoothed neighborhood (unsharp mask style)
        box = np.full((K, K), -1.0 / (K * K), dtype=np.float64)
        box[h, h] += 2.0
        return box

    raise ValueError(f"Unknown kernel name: {name}")


def pad_columns(block: np.ndarray, h: int, border: BorderMode) -> np.ndarray:
    """Pad left and right columns of a 2D array by h pixels using the border rule."""
    if h == 0:
        return block
    if border == "zero":
        return np.pad(block, ((0, 0), (h, h)), mode="constant", constant_values=0)
    if border == "replicate":
        return np.pad(block, ((0, 0), (h, h)), mode="edge")
    raise ValueError(f"Unsupported border mode: {border}")


def pad_full_image(image: np.ndarray, h: int, border: BorderMode) -> np.ndarray:
    """Pad all four sides of a 2D grayscale image by h pixels."""
    if h == 0:
        return image
    if border == "zero":
        return np.pad(image, ((h, h), (h, h)), mode="constant", constant_values=0)
    if border == "replicate":
        return np.pad(image, ((h, h), (h, h)), mode="edge")
    raise ValueError(f"Unsupported border mode: {border}")


def _convolve_padded_valid_float(padded: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute exact valid-region float64 correlation on a pre-padded 2D array.

    Using cv2.filter2D with BORDER_CONSTANT on the inner valid region after explicit
    padding guarantees identical floating-point results between sequential full-image
    execution and distributed halo-exchanged row/block execution.
    """
    K = kernel.shape[0]
    h = halo_width(K)
    cv2.setNumThreads(1)
    # filter2D with ddepth=CV_64F computes exact correlation at every interior pixel;
    # slicing [h:-h, h:-h] extracts only pixels whose full KxK footprint lies inside `padded`.
    full = cv2.filter2D(
        padded.astype(np.float64, copy=False),
        ddepth=cv2.CV_64F,
        kernel=kernel,
        borderType=cv2.BORDER_CONSTANT,
    )
    if h == 0:
        return full
    return full[h:-h, h:-h]


def apply_kernel_on_halo_block(
    local_with_halo: np.ndarray,
    my_rows: int,
    W: int,
    K: int,
    kernel_name: KernelName,
    border: BorderMode = "zero",
) -> np.ndarray:
    """Apply filter to a local block of shape (my_rows + 2*h, W) that already has top/bottom halos.

    Returns an 8-bit grayscale array of shape (my_rows, W).
    """
    h = halo_width(K)
    expected_shape = (my_rows + 2 * h, W)
    if local_with_halo.shape != expected_shape:
        raise ValueError(f"Expected local_with_halo shape {expected_shape}, got {local_with_halo.shape}")

    # Horizontal boundaries are local to every rank (each rank owns full width W).
    padded = pad_columns(local_with_halo, h, border)

    if kernel_name == "sobel_mag":
        kx = build_kernel("sobel_x", K)
        ky = build_kernel("sobel_y", K)
        gx = _convolve_padded_valid_float(padded, kx)
        gy = _convolve_padded_valid_float(padded, ky)
        mag = np.hypot(gx, gy)
        return np.clip(np.rint(mag), 0, 255).astype(np.uint8)

    kernel = build_kernel(kernel_name, K)
    res = _convolve_padded_valid_float(padded, kernel)
    if kernel_name in ("sobel_x", "sobel_y"):
        res = np.abs(res)
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


def apply_kernel_on_2d_halo_tile(
    tile_with_halo: np.ndarray,
    tile_h: int,
    tile_w: int,
    K: int,
    kernel_name: KernelName,
) -> np.ndarray:
    """Apply filter to a 2D tile of shape (tile_h + 2*h, tile_w + 2*h) with all 4 halos populated."""
    h = halo_width(K)
    expected_shape = (tile_h + 2 * h, tile_w + 2 * h)
    if tile_with_halo.shape != expected_shape:
        raise ValueError(f"Expected tile_with_halo shape {expected_shape}, got {tile_with_halo.shape}")

    if kernel_name == "sobel_mag":
        kx = build_kernel("sobel_x", K)
        ky = build_kernel("sobel_y", K)
        gx = _convolve_padded_valid_float(tile_with_halo, kx)
        gy = _convolve_padded_valid_float(tile_with_halo, ky)
        mag = np.hypot(gx, gy)
        return np.clip(np.rint(mag), 0, 255).astype(np.uint8)

    kernel = build_kernel(kernel_name, K)
    res = _convolve_padded_valid_float(tile_with_halo, kernel)
    if kernel_name in ("sobel_x", "sobel_y"):
        res = np.abs(res)
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


def sequential_filter(
    image: np.ndarray,
    K: int,
    kernel_name: KernelName = "box",
    border: BorderMode = "zero",
) -> np.ndarray:
    """Sequential baseline image filter (8-bit grayscale row-major input -> uint8 output)."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Input image must be a 2D uint8 grayscale array")
    H, W = image.shape
    h = halo_width(K)
    # Build top/bottom global boundary rows using the same rule as rank 0 and rank p-1
    if h == 0:
        local_with_halo = image
    elif border == "zero":
        local_with_halo = np.pad(image, ((h, h), (0, 0)), mode="constant", constant_values=0)
    elif border == "replicate":
        local_with_halo = np.pad(image, ((h, h), (0, 0)), mode="edge")
    else:
        raise ValueError(f"Unsupported border mode: {border}")
    return apply_kernel_on_halo_block(local_with_halo, H, W, K, kernel_name, border)


def generate_synthetic_image(H: int, W: int, seed: int = 42, pattern: str = "random") -> np.ndarray:
    """Generate a deterministic 8-bit grayscale test image (Section V-B)."""
    if pattern == "random":
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=(H, W), dtype=np.uint8)

    y = np.linspace(0, 1, H, dtype=np.float64)[:, None]
    x = np.linspace(0, 1, W, dtype=np.float64)[None, :]

    if pattern == "geometric":
        # Rich edges, circles, and high-frequency textures ideal for Blur/Sobel/Sharpen demos
        base = 110.0 + 45.0 * np.sin(8.0 * math.pi * x) * np.cos(8.0 * math.pi * y)
        cx, cy = 0.5, 0.5
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        base = np.where((r > 0.18) & (r < 0.34), 230.0, base)
        base = np.where((np.abs(x - 0.25) < 0.08) & (np.abs(y - 0.25) < 0.08), 35.0, base)
        base = np.where((np.abs(x - 0.75) < 0.10) & (np.abs(y - 0.72) < 0.10), 245.0, base)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 12.0, size=(H, W))
        return np.clip(np.rint(base + noise), 0, 255).astype(np.uint8)

    if pattern == "checkerboard":
        squares = ((np.floor(x * 12) + np.floor(y * 12)) % 2) * 210 + 22
        return squares.astype(np.uint8)

    raise ValueError(f"Unknown synthetic pattern: {pattern}")


def load_grayscale_image(path: str) -> np.ndarray:
    """Load any common image (PNG, JPG, PGM, BMP, TIF) as 2D contiguous uint8 grayscale."""
    with Image.open(path) as img:
        gray = img.convert("L")
        return np.ascontiguousarray(np.array(gray, dtype=np.uint8))


def save_grayscale_image(path: str, image: np.ndarray) -> None:
    """Save a 2D uint8 grayscale image (supports PNG, PGM, etc.)."""
    Image.fromarray(image, mode="L").save(path)


def verify_pixel_exact(seq_out: np.ndarray, par_out: np.ndarray) -> Tuple[bool, int, int]:
    """Compare sequential and parallel outputs pixel-by-pixel (Section V-E).

    Returns (is_exact, num_mismatches, max_abs_diff).
    """
    if seq_out.shape != par_out.shape:
        raise ValueError(f"Shape mismatch: {seq_out.shape} vs {par_out.shape}")
    diff = np.abs(seq_out.astype(np.int32) - par_out.astype(np.int32))
    mismatches = int(np.count_nonzero(diff))
    max_diff = int(diff.max()) if diff.size > 0 else 0
    return (mismatches == 0), mismatches, max_diff
