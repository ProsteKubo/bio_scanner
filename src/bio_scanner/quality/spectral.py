"""Measure directional repetition in native image pixels."""

from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from math import ceil, hypot, pi

import numpy as np
from PIL import Image, ImageDraw

from bio_scanner.quality.enhancement import ridge_guided_preview
from bio_scanner.core.fingertips import sample_rgb


SIZES = (24, 30, 36, 52, 76, 112)
MIN_PERIOD = 3.1
MAX_PERIOD = 24.0
MIN_CONTRAST = 1.6  # Band RMS in 8-bit gray levels.
FAINT_CONTRAST = .8
MIN_CONCENTRATION = .38
MIN_REPEAT = .32
MIN_FIT = .22
# Spacing of adjacent friction ridges on adult fingers and palms, widened for scale error.
RIDGE_PERIOD_MM = (.3, .8)
TYPICAL_RIDGE_PERIOD_MM = .45


@lru_cache(maxsize=len(SIZES))
def basis(size):
    axis = np.arange(size, dtype=np.float32) - (size - 1) / 2
    taper = np.outer(np.hanning(size), np.hanning(size))
    fx, fy = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size))
    radius, theta = np.hypot(fx, fy), np.arctan2(fy, fx)
    limits = (max(1 / MAX_PERIOD, 3.2 / size), 1 / MIN_PERIOD)
    band = (radius >= limits[0]) & (radius <= limits[1])
    return axis, taper, radius, theta, band, limits


def patch_power(patch):
    axis, taper, *_ = basis(len(patch))
    # Remove a plane so illumination and shading do not dominate the search.
    weight = np.dot(axis, axis)
    slope_x = patch.mean(axis=0) @ axis / weight
    slope_y = patch.mean(axis=1) @ axis / weight
    centered = patch - patch.mean() - slope_x * axis[None, :] - slope_y * axis[:, None]
    power = np.abs(np.fft.fft2(centered * taper, norm="ortho")) ** 2
    power[0, 0] = 0
    return power


def axial_delta(a, b):
    return abs((a - b + pi / 2) % pi - pi / 2)


def correlate(tracks, lag):
    first, second = tracks[:, :-lag], tracks[:, lag:]
    first = first - first.mean(axis=1, keepdims=True)
    second = second - second.mean(axis=1, keepdims=True)
    length = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    return (first * second).sum(axis=1) / np.maximum(length, 1e-8)


def cross_section(patch, angle, peak, limits):
    size = len(patch)
    along = np.arange(-(size * .39), size * .39 + .001, .5)
    across = np.linspace(-.18 * size, .18 * size, 5)
    normal = np.array([np.cos(angle), np.sin(angle)])
    tangent = np.array([-normal[1], normal[0]])
    xy = (size - 1) / 2 + along[None, :, None] * normal + across[:, None, None] * tangent
    raw = sample_rgb(patch[..., None], xy)[..., 0]
    axis = along - along.mean()
    trends = raw.mean(axis=1, keepdims=True) + (raw @ axis / (axis @ axis))[:, None] * axis
    tracks = raw - trends
    # Averaging power keeps the individual traces even when curved ridges shift phase.
    nfft = 1 << (4 * len(along) - 1).bit_length()
    frequencies = np.fft.rfftfreq(nfft, .5)
    power = (np.abs(np.fft.rfft(tracks * np.hanning(len(along)), n=nfft, axis=1)) ** 2).mean(axis=0)
    allowed = (frequencies >= limits[0]) & (frequencies <= limits[1]) & (abs(frequencies - peak) <= 1.1 / size)
    chosen = int(np.argmax(np.where(allowed, power, -1)))
    left, center, right = np.log(np.maximum(power[chosen - 1:chosen + 2], 1e-12))
    curvature = left - 2 * center + right
    adjustment = np.clip(.5 * (left - right) / curvature, -.5, .5) if curvature < -1e-10 else 0
    frequency = float(np.clip(frequencies[chosen] + adjustment * frequencies[1], *limits))
    lag = 2 / frequency
    repeat = np.maximum.reduce([correlate(tracks, round(lag) + offset) for offset in (-1, 0, 1)])
    alternate = correlate(tracks, max(1, round(lag / 2)))
    harmonic = 2 * pi * frequency * along
    waves = np.column_stack((np.cos(harmonic), np.sin(harmonic)))
    fitted = (waves @ np.linalg.lstsq(waves, tracks.T, rcond=None)[0]).T
    residual = np.square(tracks - fitted).sum(axis=1)
    fit = np.maximum(0, 1 - residual / np.maximum(np.square(tracks).sum(axis=1), 1e-8))
    votes = (repeat >= MIN_REPEAT) & (alternate <= -.10) & (fit >= MIN_FIT)
    # A pattern at just one edge can win a window's FFT. Verify the area
    # estimate against the center of the same tracks before marking it.
    central = votes.copy()
    for half in (along <= 0, along >= 0):
        core = half & (abs(along) <= size / 4)
        energy = np.square(tracks[:, core]).sum(axis=1)
        error = np.square(tracks[:, core] - fitted[:, core]).sum(axis=1)
        central &= (error <= .65 * energy) & (energy >= MIN_CONTRAST ** 2 * np.count_nonzero(core))
    stable_center = np.count_nonzero(central) >= 4
    return frequency, votes, fit, stable_center, (xy, raw, trends + fitted, power, frequencies)


def ridge_band(pixels_per_mm: float) -> dict:
    """Convert the physical ridge spacing to source pixels and state what the pixel grid resolves."""
    shortest, longest = (period * pixels_per_mm for period in RIDGE_PERIOD_MM)
    searched = max(shortest, MIN_PERIOD), min(longest, MAX_PERIOD)
    resolvable = searched[0] < searched[1]
    return {
        "period_mm": list(RIDGE_PERIOD_MM), "period_px": [round(shortest, 2), round(longest, 2)],
        # A sampled pattern needs at least two pixels per period.
        "sampling_limit_period_mm": round(2 / pixels_per_mm, 4),
        "pixels_per_typical_ridge": round(TYPICAL_RIDGE_PERIOD_MM * pixels_per_mm, 2),
        "searched_period_px": [round(value, 2) for value in searched] if resolvable else None,
        # The share of the band, in octaves, that lies inside the searched periods.
        "searched_fraction": round(float(np.log(searched[1] / searched[0]) / np.log(longest / shortest)), 3)
        if resolvable else 0.,
    }


def measure(patch, *, charts=False):
    _, taper, radius, theta, band, limits = basis(len(patch))
    power = patch_power(patch)
    energy = float(power[band].sum())
    contrast = (energy / np.square(taper).sum()) ** .5
    angle, peak, concentration = 0., None, 0.
    traces = None
    frequency, vote_count, fit, stable_center = None, 0, 0., False
    if energy > 1e-8:
        peak_index = np.unravel_index(np.argmax(np.where(band, power, -1)), power.shape)
        peak, angle = float(radius[peak_index]), float(theta[peak_index] % pi)
        near_peak = (abs(radius - peak) <= 1.35 / len(patch)) & (axial_delta(theta, angle) <= np.deg2rad(24))
        concentration = float(power[band & near_peak].sum() / energy)
        regular = contrast >= MIN_CONTRAST and concentration >= MIN_CONCENTRATION
        faint = contrast >= FAINT_CONTRAST and concentration >= .58
        if charts or regular or faint:
            frequency, votes, fits, stable_center, traces = cross_section(patch, angle, peak, limits)
            vote_count, fit = int(votes.sum()), float(np.median(fits))
    passed = frequency is not None and contrast >= MIN_CONTRAST and concentration >= MIN_CONCENTRATION and vote_count >= 3
    faint = FAINT_CONTRAST <= contrast < MIN_CONTRAST and concentration >= .58 and vote_count >= 4 and fit >= .42
    values = {
        "frequency": frequency, "angle": angle, "contrast": float(contrast), "concentration": concentration,
        "votes": vote_count, "fit": fit, "passed": passed, "faint": faint, "stable_center": stable_center,
    }
    if charts:
        values["charts"] = chart_data(power, band, limits, peak, angle, traces)
    return values


def chart_data(power, band, limits, peak, angle, traces):
    size = len(power)
    strongest = max(float(power.max()), 1e-12)
    db = 10 * np.log10(np.maximum(power / strongest, 1e-5))
    grid = np.rint((np.fft.fftshift(db) + 50) * (255 / 50)).astype(np.uint8)
    total = float(power.sum())
    result = {
        "size_px": size, "log_power": b64encode(grid.tobytes()).decode("ascii"), "display_floor_db": -50,
        "ridge_band_cycles_per_px": [round(value, 5) for value in limits],
        "ridge_band_power_fraction": round(float(power[band].sum()) / total, 4) if total else None,
    }
    if traces is None:
        return result
    xy, raw, fitted, profile_power, frequencies = traces
    # The center line is always displayed, including when adjacent lines pass and it doesn't.
    center = len(xy) // 2
    profile_peak = max(float(profile_power[1:].max()), 1e-12)
    plotted = (frequencies > 0) & (frequencies <= .5)
    profile_db = 10 * np.log10(np.maximum(profile_power[plotted] / profile_peak, 1e-5))
    result.update(
        fft_peak_xy=[round(peak * np.cos(angle), 5), round(peak * np.sin(angle), 5)],
        profile={
            "lines": xy[:, [0, -1], :].round(2).tolist(), "step_px": .5,
            "gray": raw[center].round(2).tolist(), "fit": fitted[center].round(2).tolist(),
            "frequency_step": float(frequencies[1]), "power_db": [-50, *profile_db.round(2).tolist()],
        },
    )
    return result


def window_positions(length, size):
    end = length - size
    intervals = min(16, max(1, ceil(end / (size / 3))))
    return np.unique(np.rint(np.linspace(0, end, intervals + 1)).astype(int))


def concurrence(windows):
    # Nearby centers and similar frequency and orientation corroborate a local patch.
    groups = {size: [window for window in windows if window["size"] == size] for size in SIZES}
    for index, size in enumerate(SIZES[:-1]):
        for first in groups[size]:
            x, y = first["x"] + size / 2, first["y"] + size / 2
            for larger in SIZES[index + 1:index + 3]:
                for second in groups[larger]:
                    if (hypot(x - second["x"] - larger / 2, y - second["y"] - larger / 2) <= .38 * size
                            and axial_delta(first["angle"], second["angle"]) <= np.deg2rad(25)
                            and .8 <= first["frequency"] / second["frequency"] <= 1.25):
                        first["supported"] = second["supported"] = True
                        first["coverage_anchor"] = first["stable_center"]


def area_coverage(windows, tested, shape, polygon, *, details):
    height, width = shape
    scale = min(1, 384 / max(shape))
    size = (max(1, ceil(width * scale)), max(1, ceil(height * scale)))
    mask = Image.new("1", size, polygon is None)
    if polygon is not None:
        ImageDraw.Draw(mask).polygon([(x * scale, y * scale) for x, y in polygon], fill=1)
    bounds = np.asarray(mask)
    denominator = int(bounds.sum())
    supported = [(item["x"], item["y"], item["size"]) for item in windows if item.get("coverage_anchor")]
    fractions = []
    for boxes in (tested, supported):
        raster = Image.new("1", size)
        draw = ImageDraw.Draw(raster)
        for x, y, side in boxes:
            # Count the central half of each window so its edge cannot inflate mapped support.
            inset = side / 4
            left, top = ceil((x + inset) * scale), ceil((y + inset) * scale)
            right = ceil((x + side - inset) * scale) - 1
            bottom = ceil((y + side - inset) * scale) - 1
            if left <= right and top <= bottom:
                draw.rectangle((left, top, right, bottom), fill=1)
        covered = np.asarray(raster) & bounds
        fractions.append(round(float(covered.sum() / denominator), 4) if denominator else 0.)
    overlay = None
    if details and supported:
        tint = Image.new("RGBA", size, "#74e3bf")
        tint.putalpha(Image.fromarray(covered.astype(np.uint8) * 105))
        output = BytesIO()
        tint.save(output, "PNG")
        overlay = "data:image/png;base64," + b64encode(output.getvalue()).decode("ascii")
    return fractions[0], fractions[1], overlay


def representative_windows(candidates, diagnostics):
    ordered = sorted(candidates, key=lambda item: (item.get("supported", False) and not item["faint"],
                                                   item["passed"], strength(item)), reverse=True)
    chosen = []
    for window in ordered:
        x, y, size = window["x"], window["y"], window["size"]
        if all(hypot(x + size / 2 - prev["x"] - prev["size"] / 2,
                     y + size / 2 - prev["y"] - prev["size"] / 2) >= .65 * min(size, prev["size"])
               for prev in chosen):
            chosen.append(window)
        if len(chosen) == 5:
            break
    if diagnostics:
        weak = [item for item in diagnostics if all(
            hypot(item["x"] + item["size"] / 2 - prev["x"] - prev["size"] / 2,
                  item["y"] + item["size"] / 2 - prev["y"] - prev["size"] / 2) >= min(item["size"], prev["size"])
            for prev in chosen)]
        if weak:
            # The most directional rejected patch makes a useful side-by-side check.
            chosen.append(max(weak, key=strength))
    return chosen


def strength(item):
    return item["contrast"] * item["concentration"] * (.25 + item["fit"])


def assess(
    pixels: np.ndarray, origin: tuple[int, int], polygon: list[tuple[float, float]] | None,
    pixels_per_mm: float | None, scale_method: str | None, *, details: bool = True, keep_windows: bool = False,
) -> dict:
    """Return regional statistics and up to six browsable native-pixel windows."""
    height, width = pixels.shape
    local_polygon = [(x - origin[0], y - origin[1]) for x, y in polygon] if polygon is not None else None
    mask = None
    if local_polygon is not None:
        raster = Image.new("1", (width, height))
        ImageDraw.Draw(raster).polygon(local_polygon, fill=1)
        mask = np.asarray(raster)

    scale = ridge_band(pixels_per_mm) if pixels_per_mm is not None else None
    period_px = None

    # A landmark estimate is too uncertain to exclude a pattern by its physical spacing.
    if scale is not None:
        scale["limits_support"] = scale_method == "reference_line"

        if scale["limits_support"]:
            period_px = [period * pixels_per_mm for period in RIDGE_PERIOD_MM]

    tested, candidates, faint_windows, diagnostics = [], [], [], []
    all_windows = []
    for size in SIZES:
        if size > min(height, width):
            break
        columns = window_positions(width, size)
        for y in window_positions(height, size):
            for x in columns:
                if mask is not None and not mask[y:y + size, x:x + size].all():
                    continue
                values = measure(pixels[y:y + size, x:x + size])
                values.update(x=int(x), y=int(y), size=size)

                # The measurement is unchanged, so the physical band can remove support and never add it.
                if period_px is not None and values["frequency"] is not None:
                    if not period_px[0] <= 1 / values["frequency"] <= period_px[1]:
                        values.update(passed=False, faint=False)

                all_windows.append(values)
                tested.append((x, y, size))
                if values["passed"]:
                    candidates.append(values)
                elif values["faint"]:
                    faint_windows.append(values)
                else:
                    diagnostics.append(values)

    concurrence(candidates)
    if faint_windows:
        # Faint evidence cannot corroborate a strong window into the main coverage estimate.
        concurrence([item.copy() for item in candidates] + faint_windows)
    faint_supported = [item for item in faint_windows if item.get("supported")]
    corroborated = sum(bool(item.get("supported")) for item in candidates)
    sampled, supported, overlay = area_coverage(candidates, tested, pixels.shape, local_polygon, details=details)
    statuses = (("supported", corroborated), ("candidate", candidates), ("faint", faint_supported),
                ("unconfirmed", tested))
    quality = {
        "status": next((status for status, count in statuses if count), "too_small"),
        "tested_windows": len(tested), "candidate_windows": len(candidates), "corroborated_windows": corroborated,
        "faint_windows": len(faint_supported),
        "sampled_area_fraction": sampled, "supported_area_fraction": supported,
        "pixels_per_mm": pixels_per_mm, "scale_method": scale_method,
    }

    if scale is not None:
        quality["ridge_band"] = scale

    if corroborated:
        periods = [1 / item["frequency"] for item in candidates if item.get("supported")]
        low, median, high = np.percentile(periods, (25, 50, 75))
        quality["supported_spacing_px"] = {
            "median": round(float(median), 2), "p25": round(float(low), 2), "p75": round(float(high), 2),
        }
    if overlay is not None:
        quality["support_overlay"] = overlay
    if keep_windows:
        quality["_windows"] = all_windows
    chosen = representative_windows(candidates + faint_supported, diagnostics)
    quality["patches"] = [describe(item, pixels, origin, pixels_per_mm, details) for item in chosen]
    if quality["patches"] and quality["patches"][0]["status"] != "unconfirmed":
        quality["ridge"] = quality["patches"][0]["ridge"]
    return quality


def describe(item, pixels, origin, pixels_per_mm, details):
    x, y, size = item["x"], item["y"], item["size"]
    patch = pixels[y:y + size, x:x + size]
    values = measure(patch, charts=True) if details else item
    status = "unconfirmed"
    if item.get("supported"):
        status = "faint" if item["faint"] else "supported"
    elif item["passed"]:
        status = "candidate"
    record = {
        "status": status, "x": x + origin[0], "y": y + origin[1], "size_px": size,
        "band_contrast": round(item["contrast"], 2), "directional_band_fraction": round(item["concentration"], 3),
        "agreeing_transects": values["votes"], "profile_fit": round(values["fit"], 3),
    }
    if details:
        record.update(spectrum=values["charts"], gray_pixels=b64encode(patch.tobytes()).decode("ascii"))
    if values["frequency"] is not None:
        frequency = values["frequency"]
        record["trial_frequency_cycles_per_px"] = round(frequency, 5)
        if details and status == "supported":
            filtered = ridge_guided_preview(patch, values["angle"], 1 / frequency)
            record["ridge_preview_pixels"] = b64encode(filtered.tobytes()).decode("ascii")
        if status != "unconfirmed":
            ridge = {
                "period_px": round(1 / frequency, 2), "frequency_cycles_per_px": round(frequency, 5),
                "direction_deg": round(np.rad2deg(values["angle"] + pi / 2) % 180, 1),
            }
            if pixels_per_mm is not None:
                ridge.update(period_mm=round(1 / (frequency * pixels_per_mm), 4),
                             frequency_cycles_per_mm=round(frequency * pixels_per_mm, 4))
            record["ridge"] = ridge
    return record
