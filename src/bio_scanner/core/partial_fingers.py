"""Locate visible finger caps from a silhouette when hand landmarks are missing."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image, ImageOps

from bio_scanner.core.fingertips import MIN_PAD_SIDE_PX
from bio_scanner.core.hand_pose import HandPoseRefiner
from bio_scanner.quality.texture import scan_texture


CAP_PAD_CENTER = .47


@dataclass(frozen=True)
class FingerCap:
    point: np.ndarray
    axis: np.ndarray
    width: float
    source: str = "Finger silhouette"
    partial_pad: bool = False


@dataclass(frozen=True)
class TexturePatch:
    center: np.ndarray
    axis: np.ndarray
    size: float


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
    # Otsu can split a hand with dark creases and light pads instead of hand from backdrop,
    # which cut the lit fingertip pads out of a monochrome palm. Above what the backdrop's own
    # noise justifies, the cutoff only removes skin.
    noise = float(np.percentile(separation[background != 0], 99)) if np.any(background) else cutoff
    return (separation > max(22, min(cutoff, 5 * noise))).astype(np.uint8), background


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


def finger_caps(image: Image.Image, pose: HandPoseRefiner | None = None) -> list[FingerCap]:
    if min(image.size) < 20:
        return []
    view = ImageOps.contain(image, (640, 640), Image.Resampling.BILINEAR) if max(image.size) > 640 else image
    if view.mode != "RGB":
        view = view.convert("RGB")
    mask, background = foreground(view)
    mask = cv2.morphologyEx(cv2.medianBlur(mask, 3), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    scale = np.array([image.width / width, image.height / height])
    caps = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if min(w, h) < 8 or area < 120:
            continue

        found = []

        # A hand held close can fill the frame, but a clipped shaft that large is the backdrop.
        if area <= .72 * width * height:
            # Sample the filled silhouette, so the axis does not depend on contour vertex density.
            component = np.zeros((h, w), np.uint8)
            cv2.drawContours(component, [contour - (x, y)], -1, 1, cv2.FILLED)
            ys, xs = np.nonzero(component)
            points = np.column_stack((xs + x, ys + y))
            pieces = split_tips(points, (width, height))
            found = [cap for piece in pieces if (cap := component_cap(piece, (width, height))) is not None]
            if not found and (cap := component_cap(points, (width, height))) is not None:
                found.append(cap)

        found.extend(outline_caps(contour, (width, height)))
        # Holes inside the skin mask (speckle, spoof material) are not gaps between fingers.
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)

        for cap in found:
            # A confirmed tip can end in a smaller visible pad when an object covers the base.
            pad_scale = 1.
            if cap.source == "Skin outline" and not pad_has_foreground(mask, cap):
                pad_scale = .50
                if not pad_has_foreground(mask, replace(cap, width=cap.width * pad_scale), minimum=.80):
                    continue
            if cap.source == "Finger silhouette" and not single_finger(filled, cap):
                continue

            axis = cap.axis * scale
            across = np.array([-cap.axis[1], cap.axis[0]]) * scale
            native = FingerCap(
                cap.point * scale, axis / np.linalg.norm(axis), cap.width * np.linalg.norm(across), cap.source,
            )
            pad = replace(native, width=native.width * pad_scale, partial_pad=True) if pad_scale < 1 else native
            if pad.partial_pad and .62 * pad.width < MIN_PAD_SIDE_PX:
                continue
            # Only a verified candidate can replace a nearby detection from the other locator.
            if any(np.linalg.norm(pad.point - other.point) <= .5 * max(pad.width, other.width) for other in caps):
                continue

            # A rounded skin outline is common outside hands, so the pose model decides when it is available.
            if pose is not None and cap.source == "Skin outline":
                accepted = pose_confirms(pose, image, native)
            else:
                accepted = (
                    (background is not None and clear_boundary(background, cap)) or pad_texture_supported(image, pad)
                )

            if accepted:
                caps.append(pad)

                if len(caps) == 10:
                    return caps
    return caps


def outline_caps(contour: np.ndarray, size: tuple[int, int]) -> list[FingerCap]:
    """Find rounded ends of a skin outline, whether or not the finger behind them reaches the frame."""
    vertices = contour[:, 0, :].astype(np.float64)
    steps = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
    perimeter = float(steps.sum())
    count = int(perimeter)

    if count < 40:
        return []

    # Walk the outline in one-pixel steps, so a reach is an arc length.
    travelled = np.concatenate(([0.], np.cumsum(steps)))
    closed = np.vstack((vertices, vertices[:1]))
    marks = np.arange(count) * perimeter / count
    outline = np.column_stack([np.interp(marks, travelled, closed[:, k]) for k in (0, 1)])
    following = np.roll(outline, -1, axis=0)
    turn = np.sign(np.sum(outline[:, 0] * following[:, 1] - outline[:, 1] * following[:, 0]))
    at_frame = np.any((outline <= 1) | (outline >= np.asarray(size) - 2), axis=1)
    framed = np.concatenate(([0], np.cumsum(np.tile(at_frame, 3))))
    widest = .30 * max(size)
    caps = []

    def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def ends(reach: int) -> tuple[np.ndarray, np.ndarray]:
        return np.roll(outline, reach, axis=0), np.roll(outline, -reach, axis=0)

    # A free finger end: the outline turns back on itself, and both flanks run on behind the cap.
    reach = 11.

    while reach < min(.5 * count - 1, 2.1 * widest):
        span = round(reach)
        reach *= 1.1
        before, after = ends(span)
        chord = after - before
        width = np.linalg.norm(chord, axis=1)
        rise = outline - (before + after) / 2
        nearer, farther = ends(span // 2), ends(span // 4)
        index = np.arange(count) + count
        height = np.linalg.norm(rise, axis=1)
        flanks = [np.abs(cross(far - near, rise)) / np.linalg.norm(far - near, axis=1)
                  for far, near in zip((before, after), nearer, strict=True)]
        sides = [np.linalg.norm(outline - near, axis=1) for near in nearer]
        close = ends(max(4, span // 12))
        bend = np.linalg.norm(outline - (close[0] + close[1]) / 2, axis=1)
        sharp = (turn * cross(outline - close[0], close[1] - outline) > 0) & (
            bend >= .30 * np.linalg.norm(close[1] - close[0], axis=1)
        )
        cornered = np.concatenate(([0], np.cumsum(np.tile(sharp, 3))))
        passed = (
            (width >= 7) & (width <= widest) & (span >= 1.5 * width) & (span <= 2.1 * width)
            & (height >= .95 * width) & (flanks[0] <= .5 * height) & (flanks[1] <= .5 * height)
            & (np.abs(np.sum(rise * chord, axis=1)) <= .20 * width ** 2)
            & (turn * cross(outline - before, after - outline) > 0)
            # A disc bulges behind its cap, a cut shaft is flat, and a corner is pointed or has splayed flanks.
            & (np.linalg.norm(nearer[1] - nearer[0], axis=1) <= 1.12 * width)
            & (np.minimum(*sides) >= .8 * np.maximum(*sides))
            & (cornered[index + span // 2 + 1] == cornered[index - span // 2])
            & (np.linalg.norm(farther[1] - farther[0], axis=1) >= .55 * width)
            & (np.linalg.norm(outline - (farther[0] + farther[1]) / 2, axis=1) >= .10 * width)
            & (framed[index + span + 1] == framed[index - span])
        )

        for i in np.flatnonzero(passed):
            skew = abs(float(rise[i] @ chord[i])) / width[i] ** 2
            caps.append((skew, FingerCap(outline[i], rise[i] / np.linalg.norm(rise[i]), float(width[i]), "Skin outline")))

    # Fingers held together: each end is a bump between two notches of the shared outline.
    before, after = ends(6)
    dent = np.where(turn * cross(outline - before, after - outline) < 0,
                    np.linalg.norm(outline - (before + after) / 2, axis=1), 0.)
    deepest = np.max([np.roll(dent, shift) for shift in range(-6, 7)], axis=0)
    notches = np.flatnonzero((dent >= 2) & (dent == deepest)).tolist()

    for start, stop in zip(notches, [*notches[1:], *(notch + count for notch in notches[:1])]):
        if len(notches) < 2 or framed[count + stop + 1] != framed[count + start]:
            continue

        arc = outline[np.arange(start, stop + 1) % count]
        chord = arc[-1] - arc[0]
        width = float(np.linalg.norm(chord))

        if not 7 <= width <= widest:
            continue

        heights = -turn * cross(chord, arc - arc[0]) / width
        along = (arc - arc[0]) @ chord / width
        top = int(np.argmax(heights))

        if heights[top] < .22 * width or abs(along[top] - width / 2) > .32 * width:
            continue

        # Between spread fingers the notches sit at the knuckles, so measure across the end instead.
        near_end = along[heights >= heights[top] - min(.8 * width, heights[top])]
        rise = arc[top] - (arc[0] + arc[-1]) / 2
        caps.append((1., FingerCap(arc[top], rise / np.linalg.norm(rise), float(np.ptp(near_end)), "Skin outline")))

    kept = []

    for _, cap in sorted(caps, key=lambda scored: scored[0]):
        if all(np.linalg.norm(cap.point - other.point) > .5 * max(cap.width, other.width) for other in kept):
            kept.append(cap)

    return kept


def ridge_texture_patches(image: Image.Image) -> list[TexturePatch]:
    if min(image.size) < 40:
        return []
    pixels = np.asarray(image.convert("RGB"))
    mask, _ = foreground(image)
    if not mask.any():
        return []

    color = cv2.cvtColor(pixels, cv2.COLOR_RGB2YCrCb)
    chroma = color[:, :, 1].astype(np.int16) - color[:, :, 2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = sorted(
        range(1, count),
        key=lambda label: stats[label, cv2.CC_STAT_AREA],
        reverse=True,
    )
    height, width = mask.shape
    candidates = []
    for label in components[:12]:
        x, y, w, h, area = map(int, stats[label])
        if area < 1200 or min(w, h) < 40:
            continue
        # Clipped silhouettes are handled by finger_caps; texture-only candidates need a
        # contained foreground component so image-edge fabric is not mistaken for a finger.
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue

        result = scan_texture(image.crop((x, y, x + w, y + h)), (x, y))
        for window in result["windows"]:
            size = window["width"]
            if size < MIN_PAD_SIDE_PX or not window.get("cross_scale") or not window["neighbor_support"]:
                continue
            left, top = window["x"], window["y"]
            region = np.s_[top:top + size, left:left + size]
            component_coverage = np.mean(labels[region] == label)
            # The broad foreground mask admits red fabric and metal; texture-only pads
            # require a stronger skin-chroma signal as well as a fully contained window.
            skin_chroma = np.mean(chroma[region] >= 45)
            if component_coverage < .90 or skin_chroma < .65:
                continue

            angle = np.deg2rad(float(window["direction_deg"]))
            center = np.array([left + size / 2, top + size / 2], dtype=np.float64)
            axis = np.array([-np.sin(angle), np.cos(angle)])
            candidates.append((skin_chroma, window["concentration"], size,
                               TexturePatch(center, axis, float(size))))

    candidates.sort(key=lambda item: (item[1], item[0], item[2]), reverse=True)
    clusters: list[list[tuple[float, float, int, TexturePatch]]] = []
    for candidate in candidates:
        patch = candidate[3]
        touching = [
            cluster for cluster in clusters
            if any(
                np.linalg.norm(patch.center - other[3].center) <= 3 * max(patch.size, other[3].size)
                for other in cluster
            )
        ]
        if not touching:
            clusters.append([candidate])
            continue
        touching[0].append(candidate)
        for duplicate in touching[1:]:
            touching[0].extend(duplicate)
            clusters.remove(duplicate)

    return [cluster[0][3] for cluster in clusters[:6]]


def texture_crop_geometry(image: Image.Image, patch: TexturePatch) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Estimate a texture candidate's crop from foreground shape, not ridge direction."""
    mask, _ = foreground(image)
    x, y = np.rint(patch.center).astype(int)
    if mask[y, x]:
        seed = (x, y)
    else:
        radius = max(1, int(np.ceil(patch.size / 2)))
        x0, x1 = max(0, x - radius), min(image.width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(image.height, y + radius + 1)
        ys, xs = np.nonzero(mask[y0:y1, x0:x1])
        if not len(xs):
            raise ValueError("Ridge texture candidate is not inside a foreground component.")
        nearest = np.argmin((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2)
        seed = (int(xs[nearest] + x0), int(ys[nearest] + y0))

    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = int(np.ceil(distance[seed[1], seed[0]] + patch.size))
    x0, x1 = max(0, x - radius), min(image.width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(image.height, y + radius + 1)
    count, labels, _, _ = cv2.connectedComponentsWithStats(mask[y0:y1, x0:x1], connectivity=8)
    label = int(labels[seed[1] - y0, seed[0] - x0])
    if label == 0 or count <= label:
        raise ValueError("Ridge texture candidate is not inside a foreground component.")

    ys, xs = np.nonzero(labels == label)
    points = np.column_stack((xs + x0, ys + y0)).astype(np.float64)
    _, eigenvectors, _ = cv2.PCACompute2(points, mean=None)
    axis = eigenvectors[0]
    across = eigenvectors[1]
    projections = (points - patch.center) @ np.column_stack((axis, across))
    patch_half_extent = patch.size * .5 * np.array((np.abs(axis).sum(), np.abs(across).sum()))
    lower = np.minimum(projections.min(axis=0), -patch_half_extent)
    upper = np.maximum(projections.max(axis=0), patch_half_extent)
    center = patch.center + axis * ((lower[0] + upper[0]) / 2) + across * ((lower[1] + upper[1]) / 2)
    width, height = upper[1] - lower[1], upper[0] - lower[0]
    patch_width = 2 * patch_half_extent[1]
    local_thickness = 2 * distance[seed[1], seed[0]]
    # Keep one ridge-window of context, but exclude width contributed only by a neighbor.
    width = min(width, max(local_thickness + patch.size, patch_width))
    return center, axis, float(width), float(height)


def pad_has_foreground(mask: np.ndarray, cap: FingerCap, *, minimum: float = .64) -> bool:
    across = np.array([-cap.axis[1], cap.axis[0]])
    depths = CAP_PAD_CENTER + np.linspace(-.20, .20, 5)
    offsets = np.linspace(-.25, .25, 9)
    samples = cap.point + cap.width * (
        -depths[:, None, None] * cap.axis + offsets[None, :, None] * across
    )
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    height, width = mask.shape
    inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    covered = np.zeros(inside.shape, dtype=bool)
    covered[inside] = mask[y[inside], x[inside]] != 0
    return covered.mean() >= minimum and np.all(covered.mean(axis=1)[1:4] >= minimum - .14)


def single_finger(mask: np.ndarray, cap: FingerCap, *, minimum: float = .55) -> bool:
    """Check that the skin just behind the tip is one finger as wide as the cap.

    An arm and hand clipped by the frame can be fitted as one long silhouette whose cap
    spans several separated fingers; a line across it then crosses only one finger.
    """
    across = np.array([-cap.axis[1], cap.axis[0]])
    offsets = np.linspace(-.6, .6, 49)
    height, width = mask.shape
    runs = []
    for depth in (.20, .30, .40):
        line = cap.point - depth * cap.width * cap.axis + cap.width * offsets[:, None] * across
        x, y = np.rint(line).astype(int).T
        inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        covered = np.zeros(len(offsets), dtype=bool)
        covered[inside] = mask[y[inside], x[inside]] != 0
        middle = len(offsets) // 2
        if not covered[middle]:
            runs.append(0.)
            continue
        left = right = middle
        while left > 0 and covered[left - 1]:
            left -= 1
        while right < len(offsets) - 1 and covered[right + 1]:
            right += 1
        runs.append((right - left + 1) * (offsets[1] - offsets[0]))
    return float(np.median(runs)) >= minimum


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


def pose_confirms(pose: HandPoseRefiner, image: Image.Image, cap: FingerCap) -> bool:
    """Check that the hand pose model puts a fingertip on the cap in both a wide and a tight framing."""
    across = np.array([-cap.axis[1], cap.axis[0]])

    for side, back in ((9., 3.), (6., 2.)):
        center = cap.point - back * cap.width * cap.axis
        # The model pads its input by a quarter and turns it, so that the line from the first to the tenth point is up.
        half = .4 * side * cap.width
        frame = np.tile(center, (10, 1))
        frame[0] -= half * cap.axis
        frame[9] += half * cap.axis
        frame[1] -= half * across
        frame[2] += half * across

        found = pose.predict(image, frame)
        tips = np.array([4, 8, 12, 16, 20])
        offsets = np.linalg.norm(found.points[tips] - cap.point, axis=1)
        nearest = int(np.argmin(offsets))

        if offsets[nearest] > .5 * cap.width or found.scores[tips[nearest]] < .2:
            return False

    return True


def pad_texture_supported(image: Image.Image, cap: FingerCap) -> bool:
    # On a busy backdrop, color and shape alone also pick up unrelated objects.
    center = cap.point - CAP_PAD_CENTER * cap.width * cap.axis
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
