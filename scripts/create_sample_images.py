"""Create classic and high-resolution grayscale test images in sample_images/ for live demos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import color, data

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "sample_images"


def save_png(name: str, arr: np.ndarray) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="L")
    path = OUT_DIR / name
    img.save(path)
    print(f"Created {path} ({arr.shape[0]}x{arr.shape[1]})")


def main() -> None:
    # 1. Classic 512x512 Cameraman
    cam = np.ascontiguousarray(data.camera(), dtype=np.uint8)
    save_png("cameraman_512.png", cam)

    # 2. Classic 512x512 Moon surface (great for Sharpen & Sobel)
    moon = np.ascontiguousarray(data.moon(), dtype=np.uint8)
    save_png("moon_512.png", moon)

    # 3. 512x512 Astronaut (grayscale)
    astro_rgb = data.astronaut()
    astro_gray = np.clip(np.rint(color.rgb2gray(astro_rgb) * 255.0), 0, 255).astype(np.uint8)
    save_png("astronaut_512.png", astro_gray)

    # 4. 1024x1024 Noisy Cameraman (shows clear denoising + faster parallel speedup)
    cam_1024 = cv2.resize(cam, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(42)
    noisy = np.clip(cam_1024.astype(np.float64) + rng.normal(0.0, 22.0, size=(1024, 1024)), 0, 255).astype(np.uint8)
    save_png("noisy_cameraman_1024.png", noisy)

    # 5. 1024x1024 High-Contrast Resolution & Edge Test Chart
    H, W = 1024, 1024
    chart = np.full((H, W), 28, dtype=np.uint8)
    # Checkerboard quadrant (top-left)
    for r in range(0, 512, 64):
        for c in range(0, 512, 64):
            if ((r // 64) + (c // 64)) % 2 == 0:
                chart[r : r + 64, c : c + 64] = 225
    # Concentric rings (top-right)
    yy, xx = np.ogrid[:512, :512]
    dist = np.sqrt((yy - 256) ** 2 + (xx - 256) ** 2)
    rings = ((np.sin(dist * 0.25) > 0).astype(np.uint8) * 210 + 25).astype(np.uint8)
    chart[0:512, 512:1024] = rings
    # Vertical/diagonal bars (bottom-left)
    for c in range(0, 512, 24):
        chart[512:1024, c : c + 12] = 235
    # Smooth gradient + geometric shapes (bottom-right)
    grad = np.tile(np.linspace(20, 240, 512, dtype=np.uint8), (512, 1))
    chart[512:1024, 512:1024] = grad
    cv2.circle(chart, (768, 768), 130, 255, thickness=6)
    cv2.rectangle(chart, (600, 600), (936, 936), 15, thickness=5)
    cv2.putText(chart, "MPI FILTER TEST 1024x1024", (560, 565), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    save_png("test_chart_1024.png", chart)


if __name__ == "__main__":
    main()
