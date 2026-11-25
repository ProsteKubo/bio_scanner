from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from math import ceil, floor, hypot, isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .detection import DetectedHand, HandDetector
from .fingertips import MIN_PAD_SIDE_PX, frontality, ridge_evidence
from .hand_pose import HandPoseRefiner
from .regions import (
    MIN_PALM_SPAN_PX, MIN_REGION_COVERAGE, MIN_SHARPNESS, detail, encode_preview,
    extract_regions, facing, sharpen_detail,
)
from .texture import flatten_lighting, scan_texture


MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 64_000_000


class InvalidImage(ValueError):
    pass


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def bounds(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.right, self.bottom


def load_image(source: bytes | Path) -> Image.Image:
    size = len(source) if isinstance(source, bytes) else source.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise InvalidImage("The image exceeds the 32 MiB limit.")
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as uploaded:
            if uploaded.width * uploaded.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("The image exceeds the 64 megapixel limit.")
            return ImageOps.exif_transpose(uploaded).convert("RGB")
    except InvalidImage:
        raise
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImage("Could not decode the image. Try JPEG, PNG, or WebP.") from exc


def parse_crop(value: str) -> tuple[float, float, float, float]:
    try:
        left, top, right, bottom = (float(item) for item in value.split(","))
    except ValueError as exc:
        raise ValueError("Crop must be x1,y1,x2,y2 as fractions of the full image.") from exc
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Crop must be a rectangle within the image.")
    return left, top, right, bottom


def image_area(image: Image.Image, crop: tuple[float, float, float, float] | None) -> Box:
    if crop is None:
        return Box(0, 0, image.width, image.height)
    left, top, right, bottom = crop
    x, y = floor(left * image.width), floor(top * image.height)
    area = Box(x, y, ceil(right * image.width) - x, ceil(bottom * image.height) - y)
    if min(area.width, area.height) < 8:
        raise ValueError("Select an area at least 8 pixels wide and high.")
    return area


def inspect_pad(image: Image.Image, crop: tuple[float, float, float, float]) -> dict:
    area = image_area(image, crop)
    gray = image.crop(area.bounds()).convert("L")
    sharpened = sharpen_detail(gray)
    result = {"analysis_area": asdict(area), "minimum_side_px": MIN_PAD_SIDE_PX}
    for key, raster in (("source", gray), ("sharpened", sharpened)):
        evidence = ridge_evidence(np.asarray(raster)) if min(raster.size) >= MIN_PAD_SIDE_PX else None
        result[key] = {"ridge_evidence": evidence, "preview": encode_preview(raster, lossless=True, max_side=512)}
    result["texture"] = scan_texture(gray, (area.x, area.y))
    result["lighting_corrected"] = {"preview": encode_preview(flatten_lighting(gray), lossless=True, max_side=512)}
    return result


def analyze_image(
    image: Image.Image,
    detector: HandDetector,
    crop: tuple[float, float, float, float] | None = None,
    *,
    previews: bool = False,
    rotation_retry: Callable[[Image.Image], list[DetectedHand]] | None = None,
    normalize_hand_surface: bool = False,
    pose_refiner: HandPoseRefiner | None = None,
) -> dict:
    area = image_area(image, crop)
    analysis_image = image.crop(area.bounds()) if crop is not None else image
    candidates = detector.detect(analysis_image)
    hands = screen_candidates(candidates, analysis_image, area, previews, normalize_hand_surface, pose_refiner)
    attempts = []
    if not hands and rotation_retry is not None:
        for angle in (90, -90):
            transpose = Image.Transpose.ROTATE_90 if angle == 90 else Image.Transpose.ROTATE_270
            rotated = analysis_image.transpose(transpose)
            recovered = rotation_retry(rotated)
            restored = []
            for candidate in recovered:
                points = (
                    tuple((1 - v, u) for u, v in candidate.landmarks) if angle == 90
                    else tuple((v, 1 - u) for u, v in candidate.landmarks)
                )
                restored.append(replace(candidate, landmarks=points, source=f"Rotated view ({angle:+d}° CCW)"))
            hands = screen_candidates(restored, analysis_image, area, previews, normalize_hand_surface, pose_refiner)
            attempts.append({"rotation_deg_ccw": angle, "hands": len(hands)})
            if hands:
                break
    return {
        "image": {"width": image.width, "height": image.height},
        "mode": "selected_area" if crop is not None else "whole_image",
        "analysis_area": asdict(area),
        "status": "hands_detected" if hands else "no_hands_detected",
        "candidate_count": len(candidates),
        "rotation_attempts": attempts,
        "detection": asdict(detector.profile) if hasattr(detector, "profile") else None,
        "hands": hands,
    }


def screen_candidates(
    candidates: list[DetectedHand], image: Image.Image, area: Box, previews: bool, normalize_hand_surface: bool,
    pose_refiner: HandPoseRefiner | None,
) -> list[dict]:
    located = [
        (candidate, np.asarray(candidate.landmarks) * (area.width, area.height) + (area.x, area.y))
        for candidate in candidates if len(candidate.landmarks) == 21
        and all(isfinite(x) and isfinite(y) for x, y in candidate.landmarks)
    ]
    hands = []
    pixels = np.asarray(image) if located else None
    for index, (candidate, points) in enumerate(located):
        neighbors = tuple(other for i, (_, other) in enumerate(located) if i != index)
        hand = screen_hand(
            candidate, points, neighbors, image, area, previews, normalize_hand_surface, pose_refiner, pixels,
        )
        if hand is not None:
            hands.append(hand)
    return hands


def screen_hand(
    hand: DetectedHand, points: np.ndarray, neighbors: tuple[np.ndarray, ...], image: Image.Image,
    area: Box, previews: bool, normalize_hand_surface: bool, pose_refiner: HandPoseRefiner | None,
    pixels: np.ndarray | None,
) -> dict | None:
    xs, ys = zip(*points)
    padding = 0.08 * max(max(xs) - min(xs), max(ys) - min(ys))
    left = max(area.x, floor(min(xs) - padding))
    top = max(area.y, floor(min(ys) - padding))
    right = min(area.right, ceil(max(xs) + padding))
    bottom = min(area.bottom, ceil(max(ys) + padding))
    if right <= left or bottom <= top:
        return None
    bounds = Box(left, top, right - left, bottom - top)

    wrist, index_knuckle, middle_knuckle, little_knuckle = (points[i] for i in (0, 5, 9, 17))
    palm_span = hypot(index_knuckle[0] - little_knuckle[0], index_knuckle[1] - little_knuckle[1])
    offset = np.array([area.x, area.y])
    sharpness = palm_sharpness(image, wrist - offset, middle_knuckle - offset, palm_span)
    surface = facing(points, hand.handedness)
    world = np.asarray(hand.world_landmarks) if hand.world_landmarks is not None else None
    if world is not None and (world.shape != (21, 3) or not np.isfinite(world).all()):
        world = None
    projected = frontality(world)
    surface["frontality"] = round(projected, 3) if projected is not None else None
    regions = extract_regions(image, area.bounds(), points, palm_span, surface["view"], previews, world,
                              normalize_hand_surface=normalize_hand_surface, neighbors=neighbors,
                              pose_refiner=pose_refiner, image_pixels=pixels)
    touches_edge = (
        min(xs) < area.x + 2
        or min(ys) < area.y + 2
        or max(xs) > area.right - 2
        or max(ys) > area.bottom - 2
    )

    reasons = []
    if palm_span < MIN_PALM_SPAN_PX:
        reasons.append("small_palm_span")
    if sharpness is None or sharpness < MIN_SHARPNESS:
        reasons.append("low_palm_detail")
    if not regions:
        reasons.append("palm_geometry_unavailable")
    elif "outside_analysis_area" in regions[0]["reasons"]:
        reasons.append("palm_outside_analysis_area")

    review = []
    if touches_edge:
        review.append("possible_edge_clipping")
    if 0.8 * MIN_PALM_SPAN_PX <= palm_span <= 1.2 * MIN_PALM_SPAN_PX:
        review.append("borderline_palm_span")
    if sharpness is not None and 0.75 * MIN_SHARPNESS <= sharpness <= 1.25 * MIN_SHARPNESS:
        review.append("borderline_palm_detail")

    return {
        "box": asdict(bounds),
        "landmarks": [{"x": round(float(x), 2), "y": round(float(y), 2)} for x, y in points],
        "handedness": hand.handedness,
        "handedness_score": hand.handedness_score,
        "detection_source": hand.source,
        "surface": surface,
        "usable_for_roi": not reasons,
        "reasons": reasons,
        "review_reasons": review,
        "palm_span_px": round(palm_span, 2),
        "palm_sharpness": round(sharpness, 2) if sharpness is not None else None,
        "screening_thresholds": {"palm_span_px": MIN_PALM_SPAN_PX, "sharpness": MIN_SHARPNESS,
                                 "coverage": MIN_REGION_COVERAGE},
        "regions": regions,
        "fingerprint_inputs": [region["name"] for region in regions
                               if region["kind"] == "fingertip" and region["status"] == "extracted"],
    }


def palm_sharpness(
    image: Image.Image,
    wrist: np.ndarray,
    knuckle: np.ndarray,
    span: float,
) -> float | None:
    # Sample the middle of the palm so background edges affect the score less.
    center_x = (wrist[0] + knuckle[0]) / 2
    center_y = (wrist[1] + knuckle[1]) / 2
    radius = round(span * 0.22)
    left = max(0, floor(center_x - radius))
    top = max(0, floor(center_y - radius))
    right = min(image.width, ceil(center_x + radius))
    bottom = min(image.height, ceil(center_y + radius))
    if min(right - left, bottom - top) < 5:
        return None
    pixels = np.asarray(image.crop((left, top, right, bottom)).convert("L"), dtype=np.float32)
    return detail(pixels)
