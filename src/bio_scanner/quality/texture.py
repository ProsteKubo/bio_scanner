"""Locate patches of periodic texture without assuming the visible surface is skin."""

from math import ceil, hypot, sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from bio_scanner.core.fingertips import MIN_PAD_SIDE_PX, repeated_profile, ridge_window
from bio_scanner.quality.spectral import assess

WINDOW_SIZES = (24, 32, 40)


def positions(length: int, size: int, step: int) -> list[int]:
    end = length - size
    return sorted(set(range(0, end + 1, step)) | {end})


def scan_texture(
    image: Image.Image, origin: tuple[int, int] = (0, 0), *, polygon=None,
    include_spectrum: bool = False, pixels_per_mm: float | None = None, scale_method: str | None = None,
    spectral_details: bool = True,
) -> dict:
    """Measure original pixels and report window positions in source-image coordinates."""
    pixels = np.asarray(image if image.mode == "L" else image.convert("L"))
    height, width = pixels.shape
    if min(width, height) < MIN_PAD_SIDE_PX:
        result = {"status": "too_small", "tested_windows": 0, "scales_with_support": [], "windows": []}
        if include_spectrum:
            result["spectral_quality"] = assess(pixels, origin, polygon, pixels_per_mm, scale_method, details=spectral_details)
        return result
    mask = None
    if polygon is not None:
        raster = Image.new("L", (width, height))
        ImageDraw.Draw(raster).polygon([(float(x - origin[0]), float(y - origin[1])) for x, y in polygon], fill=1)
        mask = np.asarray(raster)

    reported = []
    tested = 0
    for size in WINDOW_SIZES:
        if size > min(width, height):
            continue
        step = max(size // 4, ceil(sqrt(width * height / 900)), ceil(max(width, height) / 120))
        candidates = []
        columns = positions(width, size, step)
        for y in positions(height, size, step):
            for x in columns:
                if mask is not None and mask[y:y + size, x:x + size].mean() < .90:
                    continue
                tested += 1
                patch = pixels[y:y + size, x:x + size]
                values = ridge_window(patch)
                if values is None:
                    continue
                contrast, concentration, period, angle = values
                if contrast >= 1.55 and concentration >= .53 and repeated_profile(patch, angle, period):
                    candidates.append((x, y, contrast, concentration, period, angle))

        coherent = set()
        for index, (x, y, _, _, period, angle) in enumerate(candidates):
            for other in range(index + 1, len(candidates)):
                xx, yy, _, _, pp, aa = candidates[other]
                if yy - y > size:
                    break
                distance = hypot(xx - x, yy - y)
                direction_delta = abs((angle - aa + np.pi / 2) % np.pi - np.pi / 2)
                if .4 * size <= distance <= size and direction_delta <= np.deg2rad(30) and .7 <= period / pp <= 1.43:
                    coherent.update((index, other))
        for index, (x, y, contrast, concentration, period, angle) in enumerate(candidates):
            reported.append({
                "x": origin[0] + x, "y": origin[1] + y, "width": size, "height": size,
                "period_px": round(period, 2), "direction_deg": round((np.rad2deg(angle) + 90) % 180, 1),
                "band_contrast": round(contrast, 2), "concentration": round(concentration, 3),
                "neighbor_support": index in coherent,
            })
    # Corroborate the same patch at different scales, even inside a large mixed rectangle.
    groups = {size: [item for item in reported if item["width"] == size] for size in WINDOW_SIZES}
    scales = [size for size, windows in groups.items() if any(item["neighbor_support"] for item in windows)]
    for i, size in enumerate(WINDOW_SIZES):
        for larger in WINDOW_SIZES[i + 1:]:
            agree_on_location(groups[size], groups[larger])
    reported.sort(key=lambda window: (window.get("cross_scale", False), window["neighbor_support"],
                                     window["concentration"]), reverse=True)
    status = "unconfirmed"
    if reported:
        status = "supported" if reported[0].get("cross_scale") else "candidate"
    result = {
        "status": status,
        "tested_windows": tested, "scales_with_support": scales, "candidate_windows": len(reported),
        "windows": reported[:48],
    }
    if include_spectrum:
        result["spectral_quality"] = assess(pixels, origin, polygon, pixels_per_mm, scale_method, details=spectral_details)
    return result


def agree_on_location(smaller: list[dict], larger: list[dict]) -> None:
    for first in smaller:
        x, y = first["x"] + first["width"] / 2, first["y"] + first["height"] / 2
        for second in larger:
            if not (first["neighbor_support"] or second["neighbor_support"]):
                continue
            xx, yy = second["x"] + second["width"] / 2, second["y"] + second["height"] / 2
            direction_delta = abs((first["direction_deg"] - second["direction_deg"] + 90) % 180 - 90)
            period_ratio = first["period_px"] / second["period_px"]
            if hypot(xx - x, yy - y) <= first["width"] / 2 and .75 <= period_ratio <= 1.33 and direction_delta <= 25:
                first["cross_scale"] = second["cross_scale"] = True


def flatten_lighting(gray: Image.Image) -> Image.Image:
    """Visualize source detail with a fixed gain after subtracting slow light variation."""
    native = np.asarray(gray, dtype=np.int16)
    light = np.asarray(gray.filter(ImageFilter.GaussianBlur(7)), dtype=np.int16)
    return Image.fromarray(np.clip(128 + 3 * (native - light), 0, 255).astype(np.uint8))
