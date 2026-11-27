"""NIST NFIQ 2 scoring at a declared 500 PPI."""

import csv
from math import isclose, isfinite
from pathlib import Path
from shutil import which
from subprocess import DEVNULL, TimeoutExpired, run
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from bio_scanner.quality.enhancement import lighting_stages, ridge_local_contrast

TARGET_PPI = 500
NOMINAL_RIDGE_PERIOD_PX = 10
MAX_WIDTH_PX = 799
MAX_HEIGHT_PX = 999


def best_score(readings) -> int | None:
    scores = (variant["score"] for row in readings
              for variant in (row, row.get("lighting_corrected", {}), row.get("local_contrast", {}))
              if variant.get("status") == "scored")
    return max(scores, default=None)


def score_photo(
    image: Image.Image, spectral: dict, source_ppi: float | None = None, scale_method: str | None = None,
    *, native_size: tuple[float, float] | None = None,
) -> dict:
    spacing = spectral.get("supported_spacing_px")
    if spacing and scale_method != "reference_line":
        source_ppi = spacing["median"] * TARGET_PPI / NOMINAL_RIDGE_PERIOD_PX
        scale_method = "ridge_spacing"
    raw = score(image, source_ppi, scale_method, native_size=native_size)
    if spacing:
        raw["ridge_spacing_px"] = spacing
        raw["supported_area_fraction"] = spectral["supported_area_fraction"]
    if scale_method == "ridge_spacing":
        raw["nominal_ridge_period_px"] = NOMINAL_RIDGE_PERIOD_PX
    if raw["status"] in ("scored", "rejected") and (
        spectral.get("supported_area_fraction", 0) > 0 or scale_method == "mediapipe_world_landmarks"
    ):
        luminance = np.asarray(image.convert("L"))
        corrected = Image.fromarray(lighting_stages(luminance)["lighting_stack"])
        raw["lighting_corrected"] = score(corrected, source_ppi, scale_method, native_size=native_size)
        if spacing:
            raster_period = spacing["median"] * image.width / (native_size or image.size)[0]
            enhanced = Image.fromarray(ridge_local_contrast(luminance, raster_period))
            raw["local_contrast"] = score(enhanced, source_ppi, scale_method, native_size=native_size)
    return raw


def scan_ppi(image: Image.Image) -> float | None:
    """Read DPI from an image explicitly identified as a contact scan."""
    dpi = image.info.get("dpi")
    if not isinstance(dpi, (tuple, list)) or len(dpi) != 2:
        return None
    try:
        x, y = (float(value) for value in dpi)
    except (TypeError, ValueError):
        return None
    if x <= 0 or y <= 0 or not (isfinite(x) and isfinite(y)) or not isclose(x, y, rel_tol=.001):
        return None
    return x + (y - x) / 2


def scoring_raster(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    gray = image.convert("L")
    if gray.size != size:
        gray = gray.resize(size, Image.Resampling.LANCZOS)
    # A photo's RGB ICC profile is invalid on the grayscale scoring raster.
    gray.info.clear()
    return gray


def score(
    image: Image.Image, source_ppi: float | None, scale_method: str | None,
    *, capture: str = "photo", native_size: tuple[float, float] | None = None,
) -> dict:
    """Score only real crop pixels, resampled according to the declared scale."""
    width, height = native_size or image.size
    ppi = round(source_ppi, 2) if source_ppi is not None and isfinite(source_ppi) else None
    record = {"capture": capture, "experimental": capture == "photo",
              "source_size_px": [round(width, 2), round(height, 2)],
              "source_ppi": None if scale_method == "ridge_spacing" else ppi,
              "scale_method": scale_method, "input_ppi": TARGET_PPI}
    if scale_method == "ridge_spacing":
        record["implied_source_ppi"] = ppi
    if source_ppi is None or not isfinite(source_ppi) or source_ppi <= 0:
        return {**record, "status": "needs_scale"}

    target_width, target_height = width / source_ppi * TARGET_PPI, height / source_ppi * TARGET_PPI
    if not (isfinite(target_width) and isfinite(target_height)):
        return {**record, "status": "too_large"}
    size = (round(target_width), round(target_height))
    record["input_size_px"] = list(size)
    # NFIQ 2.3 can pass smaller images to FingerJet using internal padding.
    if min(size) < 1:
        return {**record, "status": "too_small"}
    if size[0] > MAX_WIDTH_PX or size[1] > MAX_HEIGHT_PX:
        return {**record, "status": "too_large"}
    record["resampling"] = ("upsampled" if any(a > b for a, b in zip(size, image.size, strict=True))
                            else "downsampled" if size != image.size else "native")

    executable = which("nfiq2")
    if executable is None:
        return {**record, "status": "unavailable"}
    gray = scoring_raster(image, size)
    try:
        with TemporaryDirectory(prefix="bio-nfiq2-") as directory:
            path = Path(directory) / "fingerprint.png"
            gray.save(path, dpi=(TARGET_PPI, TARGET_PPI))
            # The crop and DPI are validated here so the tool never needs to guess
            # an incoming resolution or interactively resample an arbitrary image.
            result = run([executable, "-v", str(path)], stdin=DEVNULL, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=12, check=False)
    except (OSError, TimeoutExpired):
        return {**record, "status": "engine_error"}

    rows = csv.DictReader(result.stdout.splitlines())
    row = next(rows, {})
    value = row.get("QualityScore") or ""
    if result.returncode == 0 and value.isdecimal() and 0 <= int(value) <= 100:
        reading = {**record, "status": "scored", "score": int(value)}
        minutiae = row.get("FingerJetFX_MinutiaeCount") or ""
        if minutiae.isdecimal():
            reading["fingerjet_minutiae"] = int(minutiae)
        return reading
    error = row.get("OptionalError", "")
    if error and error != "NA":
        return {**record, "status": "rejected", "detail": error.strip()[:240]}
    return {**record, "status": "engine_error"}
