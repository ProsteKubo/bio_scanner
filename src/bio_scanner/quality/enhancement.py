"""Local luminance enhancement for visual crop review."""

from math import ceil, log, pi
from pathlib import Path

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


def enhancement_model_path() -> Path:
    return Path(__file__).resolve().parents[3] / "models" / "fsrcnn_x2.onnx"


def histogram_stretch(pixels: np.ndarray) -> np.ndarray:
    low, high = np.percentile(pixels, (1, 99))
    if high <= low:
        return pixels.copy()
    return as_gray((pixels.astype(np.float32) - low) * (255 / (high - low)))


CALIBRATED_RMS = 40


def ridge_local_contrast(pixels: np.ndarray, period: float, target_rms: float = CALIBRATED_RMS) -> np.ndarray:
    """Remove slow shading and scale existing detail over a few ridge periods."""
    source = pixels.astype(np.float32)
    sigma = max(1., 1.5 * period)
    mean = cv2.GaussianBlur(source, (0, 0), sigma)
    residual = source - mean
    variance = cv2.GaussianBlur(residual * residual, (0, 0), sigma)
    gain = np.minimum(target_rms / np.sqrt(variance + 4.), 10.)
    return as_gray(128 + gain * residual)


def global_equalization(pixels: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(pixels)


def clahe(pixels: np.ndarray, clip_limit: float, grid_size: int) -> np.ndarray:
    width, height = pixels.shape[1], pixels.shape[0]
    tiles = (max(1, min(grid_size, width)), max(1, min(grid_size, height)))
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tiles).apply(pixels)


def morphological_contrast(pixels: np.ndarray, period: float | None = None) -> np.ndarray:
    side = max(3, min(31, int(round(3 * period)) if period else 15))
    side += 1 - side % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    bright = cv2.morphologyEx(pixels, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(pixels, cv2.MORPH_BLACKHAT, kernel)
    return as_gray(pixels.astype(np.float32) + bright.astype(np.float32) - dark.astype(np.float32))


def median_denoise(pixels: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(pixels, 3)


def bilateral_denoise(pixels: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(pixels, d=5, sigmaColor=10., sigmaSpace=2.)


def wavelet_denoise(pixels: np.ndarray) -> np.ndarray:
    height, width = pixels.shape
    padded = np.pad(
        pixels.astype(np.float32), ((0, height % 2), (0, width % 2)), mode="reflect",
    )
    a = padded[0::2, 0::2]
    b = padded[0::2, 1::2]
    c = padded[1::2, 0::2]
    d = padded[1::2, 1::2]
    approximation = (a + b + c + d) / 2
    horizontal = (a - b + c - d) / 2
    vertical = (a + b - c - d) / 2
    diagonal = (a - b - c + d) / 2
    noise = float(np.median(np.abs(diagonal))) / .6745
    threshold = .5 * noise * np.sqrt(2 * log(max(2, diagonal.size)))

    def soft(values: np.ndarray) -> np.ndarray:
        return np.sign(values) * np.maximum(np.abs(values) - threshold, 0)

    horizontal, vertical, diagonal = map(soft, (horizontal, vertical, diagonal))
    output = np.empty_like(padded)
    output[0::2, 0::2] = (approximation + horizontal + vertical + diagonal) / 2
    output[0::2, 1::2] = (approximation - horizontal + vertical - diagonal) / 2
    output[1::2, 0::2] = (approximation + horizontal - vertical - diagonal) / 2
    output[1::2, 1::2] = (approximation - horizontal - vertical + diagonal) / 2
    return as_gray(output[:height, :width])


def gabor_orientation_bank(pixels: np.ndarray) -> np.ndarray:
    source = pixels.astype(np.float32)
    responses = []
    for angle in np.arange(8) * (pi / 8):
        kernel = cv2.getGaborKernel((21, 21), 4.5, angle, 8., .5, 0, ktype=cv2.CV_32F)
        kernel -= kernel.mean()
        kernel /= max(float(np.abs(kernel).sum()), 1e-8)
        responses.append(np.abs(cv2.filter2D(source, cv2.CV_32F, kernel)))
    response = np.maximum.reduce(responses)
    low, high = np.percentile(response, (1, 99))
    if high <= low:
        return np.zeros_like(pixels)
    return as_gray((response - low) * (255 / (high - low)))


def fourier_lowpass(pixels: np.ndarray, cutoff: float, order: int | None = None) -> np.ndarray:
    height, width = pixels.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.hypot(fx, fy)
    if order is None:
        transfer = radius <= cutoff
    else:
        transfer = 1 / (1 + (radius / cutoff) ** (2 * order))
    spectrum = np.fft.fft2(pixels.astype(np.float32))
    return as_gray(np.fft.ifft2(spectrum * transfer).real)


def ridge_frequency_bandpass(pixels: np.ndarray, frequency: float) -> np.ndarray:
    height, width = pixels.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.hypot(fx, fy)
    sigma = max(.008, frequency * .18)
    transfer = np.exp(-.5 * ((radius - frequency) / sigma) ** 2)
    response = np.fft.ifft2(np.fft.fft2(pixels.astype(np.float32)) * transfer).real
    limit = float(np.percentile(np.abs(response), 99))
    if limit <= 1e-8:
        return np.full_like(pixels, 128)
    return as_gray(128 + np.clip(response / limit, -1, 1) * 127)


def hong_phase_mask(pixels: np.ndarray, normal_angle: float, period: float) -> np.ndarray:
    """Experimental paired-phase ridge mask using source-supported orientation and spacing."""
    kernel = cv2.getGaborKernel(
        (11, 7), max(1., .55 * period), normal_angle, period, .5, 0, ktype=cv2.CV_32F,
    )
    kernel -= kernel.mean()
    kernel /= max(float(np.abs(kernel).sum()), 1e-8)
    source = pixels.astype(np.float32)
    top = cv2.filter2D(source, cv2.CV_32F, kernel)
    bottom = cv2.filter2D(source, cv2.CV_32F, -kernel)
    height, width = pixels.shape
    y, x = np.indices((height, width), dtype=np.float32)
    half_period = period / 2
    map_x = (x + half_period * np.cos(normal_angle)).astype(np.float32, copy=False)
    map_y = (y + half_period * np.sin(normal_angle)).astype(np.float32, copy=False)
    # The opposite-phase response is sampled half a period away to test its adjacent valley.
    shifted_bottom = cv2.remap(
        bottom, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )
    threshold = max(1., float(np.percentile(np.maximum(top, 0), 75)))
    return np.where((top > threshold) & (shifted_bottom > threshold), 255, 0).astype(np.uint8)


def rat_threshold(pixels: np.ndarray) -> np.ndarray:
    """Apply the lecture's 8x8 regional mean with 4-pixel overlapping output blocks."""
    height, width = pixels.shape
    padded_width = ceil(width / 4) * 4 + 4
    padded_height = ceil(height / 8) * 8
    padded = cv2.copyMakeBorder(
        pixels, 0, padded_height - height, 0, padded_width - width,
        cv2.BORDER_REFLECT,
    )
    output = np.full((padded_height, padded_width), 255, dtype=np.uint8)
    for y in range(0, padded_height, 8):
        for x in range(0, padded_width - 7, 4):
            block = padded[y:y + 8, x:x + 8]
            output[y:y + 8, x:x + 4] = np.where(block[:, :4] < block.mean(), 0, 255)
    return output[:height, :width]


def nonlocal_means_denoise(pixels: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(pixels, None, h=6, templateWindowSize=7, searchWindowSize=21)


def unsharp_mask(pixels: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(pixels, (0, 0), 1.2)
    return as_gray(pixels.astype(np.float32) + .8 * (pixels.astype(np.float32) - blurred))


def lanczos_upscale(pixels: np.ndarray) -> np.ndarray:
    return cv2.resize(pixels, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)


def fsrcnn_upscale(pixels: np.ndarray, model_path: Path | None = None) -> np.ndarray:
    model = model_path or enhancement_model_path()
    if not model.is_file():
        raise FileNotFoundError(f"FSRCNN x2 model is missing: {model}")
    super_resolution = cv2.dnn_superres.DnnSuperResImpl_create()
    super_resolution.readModel(str(model))
    super_resolution.setModel("fsrcnn", 2)
    return super_resolution.upsample(pixels)
