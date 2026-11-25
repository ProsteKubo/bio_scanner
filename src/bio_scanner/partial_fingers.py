"""Locate visible finger caps from a silhouette when hand landmarks are missing."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from .texture import scan_texture


@dataclass(frozen=True)
class FingerCap:
    point: np.ndarray
    axis: np.ndarray
    width: float


def foreground(image: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    pixels = np.asarray(image)
    color = cv2.cvtColor(pixels, cv2.COLOR_RGB2YCrCb)
    light, red, blue = np.moveaxis(color, -1, 0)
    tone = uniform_background(color)
    background = None if tone is None else cv2.inRange(color, tuple(map(int, tone - 18)), tuple(map(int, tone + 18)))
    chroma = red.astype(np.int16) - blue
    if np.percentile(np.abs(chroma), 95) >= 8:
        mask = (red >= 136) & (red <= 185) & (blue >= 73) & (blue <= 135) & (chroma >= 13)
        return mask.astype(np.uint8), background

    # Monochrome fingerphotos are supported when their background has a consistent tone.
    if tone is None:
        return np.zeros_like(light), None
    separation = np.abs(light.astype(np.int16) - tone[0]).astype(np.uint8)
    cutoff, _ = cv2.threshold(separation, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return (separation > max(22, cutoff)).astype(np.uint8), background


def uniform_background(color: np.ndarray) -> np.ndarray | None:
    span = min(12, min(color.shape[:2]) // 4)
    corners = [color[y, x].reshape(-1, 3) for y in (slice(0, span), slice(-span, None))
               for x in (slice(0, span), slice(-span, None))]
    quiet = [np.median(values, axis=0) for values in corners if np.max(values.std(axis=0)) < 10]
    if len(quiet) < 3:
        return None
    for tone in quiet:
        if sum(np.max(np.abs(other - tone)) <= 15 for other in quiet) >= 3:
            pixels = color[::4, ::4].astype(np.int16)
            tone = tone.astype(np.int16)
            if np.mean(np.max(np.abs(pixels - tone), axis=2) <= 18) >= .24:
                return tone
    return None


def finger_caps(image: Image.Image, *, selected_area: bool = False) -> list[FingerCap]:
    if min(image.size) < 20:
        return []
    view = ImageOps.contain(image, (640, 640), Image.Resampling.BILINEAR) if max(image.size) > 640 else image
    if view.mode != "RGB":
        view = view.convert("RGB")
    mask, background = foreground(view)
    if background is None and not selected_area:
        return []
    mask = cv2.morphologyEx(cv2.medianBlur(mask, 3), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    scale = np.array([image.width / width, image.height / height])
    caps = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 8 or not 120 <= cv2.contourArea(contour) <= .72 * width * height:
            continue
        # Sample the filled silhouette, so the axis does not depend on contour vertex density.
        component = np.zeros((h, w), np.uint8)
        cv2.drawContours(component, [contour - (x, y)], -1, 1, cv2.FILLED)
        ys, xs = np.nonzero(component)
        points = np.column_stack((xs + x, ys + y))
        pieces = split_tips(points, (width, height))
        found = [cap for piece in pieces if (cap := component_cap(piece, (width, height))) is not None]
        if not found and (cap := component_cap(points, (width, height))) is not None:
            found.append(cap)
        for cap in found:
            axis = cap.axis * scale
            across = np.array([-cap.axis[1], cap.axis[0]]) * scale
            native = FingerCap(cap.point * scale, axis / np.linalg.norm(axis), cap.width * np.linalg.norm(across))
            if (background is not None and clear_boundary(background, cap)) or (
                selected_area and pad_texture_supported(image, native)
            ):
                caps.append(native)
                if len(caps) == 6:
                    return caps
    return caps


def clear_boundary(background: np.ndarray, cap: FingerCap) -> bool:
    height, width = background.shape
    across = np.array([-cap.axis[1], cap.axis[0]])

    def agrees(points: np.ndarray) -> bool:
        x, y = np.rint(points).astype(int).T
        inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        return np.count_nonzero(background[y[inside], x[inside]]) >= 2

    front = cap.point + cap.width * np.array([.12, .22, .32])[:, None] * cap.axis
    shoulder = cap.point - cap.width * np.array([.24, .36, .48])[:, None] * cap.axis
    side = .78 * cap.width * across
    return agrees(front) and (agrees(shoulder + side) or agrees(shoulder - side))


def pad_texture_supported(image: Image.Image, cap: FingerCap) -> bool:
    # On a busy backdrop, color and shape alone also pick up unrelated objects.
    center = cap.point - .47 * cap.width * cap.axis
    radius = .24 * cap.width
    x, y = np.floor(center - radius).astype(int)
    right, bottom = np.ceil(center + radius).astype(int)
    if x < 0 or y < 0 or right > image.width or bottom > image.height:
        return False
    return scan_texture(image.crop((x, y, right, bottom)))["status"] == "supported"


def split_tips(points: np.ndarray, size: tuple[int, int]) -> list[np.ndarray]:
    # With the finger bases clipped, gaps between protruding caps can split a shared silhouette.
    edges = [(axis, side, np.count_nonzero(points[:, axis] == side))
             for axis in (0, 1) for side in (0, size[axis] - 1)]
    axis, side, contact = max(edges, key=lambda edge: edge[2])
    if contact < 24:
        return []
    column = points[:, 1 - axis]
    reach = np.full(size[1 - axis], -1, dtype=np.float32)
    np.maximum.at(reach, column, np.abs(points[:, axis] - side))
    profile = cv2.GaussianBlur(reach[None, :], (0, 0), sigmaX=2)[0]
    peaks = np.flatnonzero((profile == cv2.dilate(profile[None, :], np.ones((1, 25), np.uint8))[0]) & (profile > 24))
    cuts = []
    for left, right in zip(peaks, peaks[1:]):
        valley = left + np.argmin(profile[left:right + 1])
        depth = min(profile[left], profile[right])
        if right - left >= 16 and depth - profile[valley] >= max(8, .17 * depth):
            cuts.append(valley)
    if not cuts:
        return []
    return [points[(column >= low) & (column < high)]
            for low, high in zip([0, *cuts], [*cuts, len(reach)], strict=True)]


def component_cap(points: np.ndarray, size: tuple[int, int]) -> FingerCap | None:
    if len(points) < 120:
        return None
    center = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    across, along = axes.T
    axial = (points - center) @ along
    lateral = (points - center) @ across
    length = float(np.ptp(axial))
    depths = (axial - axial.min()) / max(length, 1)

    def width_at(a: float, b: float) -> float:
        strip = lateral[(depths >= a) & (depths <= b)]
        return float(np.ptp(strip)) if len(strip) else 0.

    width = float(np.median([width_at(start, start + .10) for start in (.35, .45, .55)]))
    if width < 7 or length < 18 or not 1.15 <= length / width <= 8 or len(points) < .66 * length * width:
        return None

    cap_band = min(.065, .16 * width / length)
    low = width_at(0, cap_band) / max(1, width_at(.16, .30))
    high = width_at(1 - cap_band, 1) / max(1, width_at(.70, .84))
    # A lateral frame edge can cut the side of a finger without hiding its cap.
    along_frame = np.abs(along) >= .45
    edge = np.any(along_frame & ((points <= 1) | (points >= np.asarray(size) - 2)), axis=1)
    low_clipped = np.count_nonzero(edge & (depths < .30)) > width * .30
    high_clipped = np.count_nonzero(edge & (depths > .70)) > width * .30
    if low_clipped == high_clipped:
        return None
    lower_tip = high_clipped
    if (low if lower_tip else high) > .80:
        return None

    tip_band = min(.035, .10 * width / length)
    band = depths <= tip_band if lower_tip else depths >= 1 - tip_band
    tip = points[band].mean(axis=0)
    if np.any(tip < 3) or np.any(tip > np.asarray(size) - 4):
        return None
    section = width_at(.16, .30) if lower_tip else width_at(.70, .84)
    tip_lateral = float((tip - center) @ across)
    if section < .60 * width or abs(tip_lateral) > .32 * width:
        return None
    return FingerCap(tip, -along if lower_tip else along, min(width, section))
