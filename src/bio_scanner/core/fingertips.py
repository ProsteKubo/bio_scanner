"""Conservative pad visibility and source-texture checks before normalization."""

from functools import lru_cache

import numpy as np


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
MIN_PAD_SIDE_PX = 24.0
MIN_PALM_FRONTALITY = 0.65
MIN_FINGER_PROJECTION = 0.74
MIN_CONTOUR_CONTRAST = 10.0
THUMB_MIN_FRONTALITY = 0.85


def frontality(world: np.ndarray | None) -> float | None:
    if world is None:
        return None
    palm_plane = np.cross(world[5] - world[0], world[17] - world[0])
    norm = np.linalg.norm(palm_plane)
    return float(abs(palm_plane[2]) / norm) if norm > 1e-8 else None


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.dot(first, second) / scale) if scale > 1e-8 else 0.0


def pad_geometry_reasons(
    finger: str, tip_index: int, view: str, points: np.ndarray, world: np.ndarray | None,
    palm_frontal: float | None, palm_axis: np.ndarray,
) -> list[str]:
    reasons = []
    if view == "dorsal":
        reasons.append("back_of_hand")
    elif view != "palmar" or palm_frontal is None or palm_frontal < MIN_PALM_FRONTALITY:
        reasons.append("pad_surface_uncertain")
    if finger == "Thumb" and (palm_frontal is None or palm_frontal < THUMB_MIN_FRONTALITY):
        reasons.append("thumb_pad_orientation_unverified")

    mcp, pip, dip, tip = points[tip_index - 3:tip_index + 1]
    distal = tip - dip
    if finger == "Thumb":
        bent = cosine(dip - pip, distal) < 0.60
    else:
        bent = (cosine(dip - pip, distal) < 0.82 or cosine(pip - mcp, dip - pip) < 0.74
                or np.dot(tip - mcp, palm_axis) < 0)
    if bent:
        reasons.append("folded_or_bent_finger")
    if world is not None:
        w_pip, w_dip, w_tip = world[tip_index - 2:tip_index + 1]
        direction = w_tip - w_dip
        projection = np.linalg.norm(direction[:2]) / max(1e-8, np.linalg.norm(direction))
        projected_length = np.linalg.norm(distal) / max(1e-8, np.linalg.norm(dip - pip))
        if ((projection < MIN_FINGER_PROJECTION and projected_length < 0.80)
                or cosine(w_dip - w_pip, direction) < 0.72):
            reasons.append("pad_points_away")

    segment = tip - dip
    length_sq = float(np.dot(segment, segment))
    if length_sq > 1:
        for other in (4, 8, 12, 16, 20):
            if other == tip_index:
                continue
            neighbor = points[other]
            fraction = np.clip(np.dot(neighbor - dip, segment) / length_sq, 0.45, 1)
            distance = np.linalg.norm(neighbor - (dip + fraction * segment))
            if distance < 0.27 * length_sq**0.5:
                reasons.append("tips_overlap")
                break
    return reasons


def near_another_hand(tip: np.ndarray, length: float, neighbors: tuple[np.ndarray, ...]) -> bool:
    for hand in neighbors:
        for index in (4, 8, 12, 16, 20):
            other_length = np.linalg.norm(hand[index] - hand[index - 1])
            if np.linalg.norm(tip - hand[index]) < 0.4 * min(length, other_length):
                return True
    return False


def sample_rgb(pixels: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
    x, y = np.moveaxis(xy, -1, 0)
    if np.any((x < 0) | (y < 0) | (x >= pixels.shape[1] - 1) | (y >= pixels.shape[0] - 1)):
        return None
    x0, y0 = x.astype(int), y.astype(int)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]
    above = (1 - dx) * pixels[y0, x0] + dx * pixels[y0, x0 + 1]
    below = (1 - dx) * pixels[y0 + 1, x0] + dx * pixels[y0 + 1, x0 + 1]
    return (1 - dy) * above + dy * below


def contour_pad(
    pixels: np.ndarray, joint: np.ndarray, tip: np.ndarray, prior_width: float,
) -> tuple[np.ndarray, float, float, dict] | None:
    delta = tip - joint
    length = np.linalg.norm(delta)
    along = delta / length
    across = np.array([-along[1], along[0]])
    offsets = np.linspace(-0.90, 0.90, 31)
    distances = np.linspace(0.36, 0.69, 6)
    xy = joint + distances[:, None, None] * delta + (offsets * prior_width)[None, :, None] * across
    stripe = sample_rgb(pixels, xy)
    if stripe is None:
        return None
    # Require a boundary at about the same lateral offset along several cross-sections.
    steps = np.linalg.norm(stripe[:, 4:] - stripe[:, :-4], axis=-1) / np.sqrt(3)
    centers = offsets[2:-2]
    edges = []
    strengths = []
    for side in (-1, 1):
        choices = np.flatnonzero((side * centers >= 0.24) & (side * centers <= 0.78))
        best = choices[np.argmax(np.median(steps[:, choices], axis=0))]
        strength = float(np.median(steps[:, best]))
        if strength < MIN_CONTOUR_CONTRAST:
            return None
        edges.append(float(centers[best]))
        strengths.append(strength)

    middle = (edges[0] + edges[1]) * prior_width / 2
    surface_width = (edges[1] - edges[0]) * prior_width
    if not 0.68 * prior_width <= surface_width <= 1.5 * prior_width:
        return None

    # A visible cap provides evidence beyond a landmark extrapolated into another finger or object.
    cap_axis = np.linspace(0.72, 1.30, 25)
    side_offsets = middle + np.array([-0.15, 0, 0.15]) * surface_width
    samples = sample_rgb(pixels, joint + cap_axis[:, None, None] * delta + side_offsets[None, :, None] * across)
    if samples is None:
        return None
    cap_steps = np.median(np.linalg.norm(samples[4:] - samples[:-4], axis=-1) / np.sqrt(3), axis=1)
    possible = np.flatnonzero((cap_axis[2:-2] >= 0.84) & (cap_axis[2:-2] <= 1.19))
    best_cap = possible[np.argmax(cap_steps[possible])]
    cap_contrast = float(cap_steps[best_cap])
    if cap_contrast < MIN_CONTOUR_CONTRAST:
        return None
    cap_fraction = cap_axis[best_cap + 2]

    center = joint + 0.59 * cap_fraction * delta + middle * across
    width = 0.64 * surface_width
    height = 0.51 * cap_fraction * length
    return center, float(width), float(height), {
        "left_edge_contrast": round(strengths[0], 2), "right_edge_contrast": round(strengths[1], 2),
        "tip_edge_contrast": round(cap_contrast, 2), "surface_width_px": round(surface_width, 2),
        "tip_refinement_px": round(float((cap_fraction - 1) * length), 2),
    }


def repeated_profile(patch: np.ndarray, angle: float, period: float) -> bool:
    size = patch.shape[0]
    samples = np.arange(-0.43 * size, 0.43 * size + 0.5)
    direction = np.array([np.cos(angle), np.sin(angle)])
    lateral = np.array([-direction[1], direction[0]])
    center = np.array([(size - 1) / 2, (size - 1) / 2])
    xyz = center + samples[:, None] * direction
    stripe = xyz[None, :, :] + (size * np.array([-0.10, 0, 0.10]))[:, None, None] * lateral
    sampled = sample_rgb(patch[..., None], stripe)
    if sampled is None:
        return False
    gradients = np.diff(sampled[..., 0], axis=1)
    lag = round(period)

    def correlation(signal: np.ndarray, offset: int) -> float:
        first, second = signal[:-offset], signal[offset:]
        first, second = first - first.mean(), second - second.mean()
        return cosine(first, second)

    return sum(
        max(correlation(signal, offset) for offset in (lag - 1, lag, lag + 1)) >= 0.38
        and correlation(signal, max(1, round(period / 2))) <= -0.15
        for signal in gradients
    ) >= 2


@lru_cache(maxsize=16)
def ridge_basis(tile: int):
    freq = np.fft.fftfreq(tile)
    fx, fy = np.meshgrid(freq, freq)
    radius = np.hypot(fx, fy)
    theta = np.arctan2(fy, fx)
    band = (radius >= max(0.08, 2.5 / tile)) & (radius <= 0.34)
    window = np.outer(np.hanning(tile), np.hanning(tile))
    return radius, theta, band, window, np.sum(window**2)


def ridge_window(patch: np.ndarray) -> tuple[float, float, float, float] | None:
    tile = patch.shape[0]
    radius, theta, band, window, weight = ridge_basis(tile)
    spectrum = np.abs(np.fft.fft2((patch - patch.mean()) * window, norm="ortho"))**2
    energy = float(spectrum[band].sum())
    if energy <= 1e-8:
        return None
    peak = np.unravel_index(np.argmax(np.where(band, spectrum, -1)), spectrum.shape)
    angle = float(theta[peak])
    axial_distance = np.abs((theta - angle + np.pi / 2) % np.pi - np.pi / 2)
    narrow = band & (axial_distance <= np.deg2rad(25)) & (np.abs(radius - radius[peak]) <= 1.5 / tile)
    return (float(np.sqrt(energy / weight)), float(spectrum[narrow].sum() / energy),
            float(1 / radius[peak]), angle)


def window_evidence(pixels: np.ndarray, tile: int) -> dict:
    height, width = pixels.shape
    contrasts, concentrations, periods, angles, locations, repeats = [], [], [], [], [], []
    columns = sorted({0, (width - tile) // 2, width - tile})
    rows = sorted({0, (height - tile) // 2, height - tile})
    for x, y in ((x, y) for y in rows for x in columns):
        patch = pixels[y:y + tile, x:x + tile]
        values = ridge_window(patch)
        if values is None:
            continue
        contrast, concentration, period, angle = values
        contrasts.append(contrast)
        concentrations.append(concentration)
        periods.append(period)
        angles.append(angle)
        locations.append(np.array([x, y]))
        repeats.append(repeated_profile(patch, angles[-1], periods[-1]))
    # A single sharp line can be directional. Requiring appreciable narrow-band energy
    # favors a run of repeated structure over a silhouette edge or smooth gradient.
    supporting = [index for index, (contrast, concentration) in enumerate(zip(contrasts, concentrations, strict=True))
                  if contrast >= 1.55 and concentration >= 0.53 and repeats[index]]
    consistent = [
        i for i in supporting if any(
            abs((angles[i] - angles[j] + np.pi / 2) % np.pi - np.pi / 2) <= np.deg2rad(35)
            and 0.67 <= periods[i] / periods[j] <= 1.5
            and np.linalg.norm(locations[i] - locations[j]) >= 0.23 * tile
            for j in supporting if j != i
        )
    ]
    # When the pad spans only one assessment window, demand a stronger signal.
    enough = bool(consistent) or (
        width - tile < 0.23 * tile and height - tile < 0.23 * tile
        and any(contrasts[i] >= 2.0 and concentrations[i] >= 0.66 for i in supporting)
    )
    return {
        "detected": enough, "band_contrast": round(max(contrasts, default=0), 2),
        "concentration": round(max(concentrations, default=0), 3),
        "windows": len(contrasts), "supporting_windows": len(supporting),
        "period_px": round(float(np.median([periods[i] for i in supporting])), 2) if supporting else None,
    }


def ridge_evidence(pixels: np.ndarray) -> dict:
    """Check repeated, directional texture at source sampling scale."""
    limit = min(pixels.shape)
    sizes = sorted({min(limit, 32), min(limit, 40)})
    findings = [window_evidence(pixels, size) for size in sizes]
    return max(findings, key=lambda result: (result["detected"], result["supporting_windows"], result["concentration"]))
