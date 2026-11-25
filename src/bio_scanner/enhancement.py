"""Local luminance enhancement for visual crop review."""

from math import ceil

import cv2
import numpy as np


def lighting_stages(pixels: np.ndarray) -> dict[str, np.ndarray]:
    """Keep geometry and use bounded gain before enhancing local detail."""
    luminance = pixels.astype(np.float32)
    sigma = max(6., min(64., min(pixels.shape) / 9))
    illumination = cv2.GaussianBlur(luminance, (0, 0), sigma)
    median_light = float(np.median(illumination))
    target = np.clip(median_light, 100, 162)
    gain = np.clip(target / np.maximum(illumination, 24), .70, 2.6)
    corrected = as_gray(luminance * gain)

    height, width = pixels.shape
    tiles = (max(1, min(8, width // 40)), max(1, min(8, height // 40)))
    denoised = cv2.bilateralFilter(corrected, d=5, sigmaColor=5., sigmaSpace=1.)
    local = cv2.createCLAHE(clipLimit=1.6, tileGridSize=tiles).apply(denoised)
    # A narrow unsharp mask avoids introducing a preferred ridge direction.
    blur = cv2.GaussianBlur(local.astype(np.float32), (0, 0), .85)
    detail = local - blur
    sharpened = as_gray(local + .55 * np.sign(detail) * np.maximum(abs(detail) - 1.25, 0))
    return {"exposure": corrected, "local_contrast": local, "lighting_stack": sharpened}


def as_gray(values: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


def lighting_readout(pixels: np.ndarray) -> dict:
    low, median, high = np.percentile(pixels, (5, 50, 95))
    return {
        "median_luminance": round(float(median), 1), "luminance_range": [round(float(low), 1), round(float(high), 1)],
        "near_black_fraction": round(float(np.mean(pixels <= 12)), 4),
        "near_white_fraction": round(float(np.mean(pixels >= 245)), 4),
    }


def ridge_guided_preview(pixels: np.ndarray, normal_angle: float, period: float) -> np.ndarray:
    """Preview an even Gabor response guided by an existing source peak."""
    sigma = .62 * period
    side = min(63, 2 * ceil(3 * sigma) + 1)
    kernel = cv2.getGaborKernel((side, side), sigma, normal_angle, period, .68, 0, ktype=cv2.CV_32F)
    kernel -= kernel.mean()
    kernel /= np.abs(kernel).sum()
    base = lighting_stages(pixels)["local_contrast"].astype(np.float32)
    response = cv2.filter2D(base, -1, kernel)
    return as_gray(base + 1.15 * response)
