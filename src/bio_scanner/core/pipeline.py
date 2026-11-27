from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from io import BytesIO, SEEK_END
from math import ceil, floor, hypot, isfinite
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from PIL import Image, ImageOps

from bio_scanner.core.detection import DetectedHand, HandDetector, same_hand
from bio_scanner.quality.enhancement_study import run_enhancement_study
from bio_scanner.quality.automatic import best_processing
from bio_scanner.core.fingertips import FINGERS, MIN_PAD_SIDE_PX, frontality, ridge_evidence
from bio_scanner.core.hand_pose import HandPoseRefiner
from bio_scanner.quality.nfiq2 import scan_ppi, score as score_nfiq2, score_photo
from bio_scanner.core.partial_fingers import CAP_PAD_CENTER, finger_caps, ridge_texture_patches, texture_crop_geometry
from bio_scanner.core.regions import (
    MIN_PALM_SPAN_PX, MIN_REGION_COVERAGE, MIN_SHARPNESS, REGION_CROP_SCALE, detail,
    extract_region, extract_regions, facing, resample, review_previews, sharpen_detail,
)
from bio_scanner.quality.spectral import assess
from bio_scanner.quality.texture import scan_texture
from bio_scanner.quality.usefulness import photo_candidates, selection, summarize, assess_candidate


MAX_IMAGE_MIB = 128
MAX_IMAGE_BYTES = MAX_IMAGE_MIB * 1024 * 1024
IMAGE_SIZE_ERROR = f"This image exceeds the {MAX_IMAGE_MIB} MiB upload limit."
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


@dataclass(frozen=True)
class ScaleEstimate:
    pixels_per_mm: float
    method: Literal["reference_line", "mediapipe_world_landmarks"]
    reference_length_px: float | None = None
    reference_length_mm: float | None = None
    landmark_pairs: int | None = None
    relative_spread: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.pixels_per_mm) or self.pixels_per_mm <= 0:
            raise ValueError("Pixels per millimeter must be a positive finite number.")
        if (self.reference_length_px is None) != (self.reference_length_mm is None):
            raise ValueError("Both reference line lengths must be provided together.")
        if self.reference_length_px is not None and (
            not isfinite(self.reference_length_px) or self.reference_length_px <= 0
            or not isfinite(self.reference_length_mm) or self.reference_length_mm <= 0
        ):
            raise ValueError("Reference lengths must be positive finite numbers.")

    @classmethod
    def from_reference_line(cls, length_px: float, length_mm: float) -> "ScaleEstimate":
        if not isfinite(length_px) or length_px < 1:
            raise ValueError("Reference line must cover at least one source pixel.")
        if not isfinite(length_mm) or length_mm <= 0:
            raise ValueError("Reference length must be greater than zero millimeters.")
        return cls(length_px / length_mm, "reference_line", length_px, length_mm)

    def as_dict(self) -> dict:
        result = {"method": self.method, "pixels_per_mm": round(self.pixels_per_mm, 4)}
        if self.reference_length_px is not None and self.reference_length_mm is not None:
            result.update(reference_length_px=round(self.reference_length_px, 2),
                          reference_length_mm=round(self.reference_length_mm, 2))
        if self.landmark_pairs is not None:
            result.update(landmark_pairs=self.landmark_pairs,
                          relative_spread_percent=round(100 * (self.relative_spread or 0), 1))
        return result


_WORLD_SCALE_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
                       (9, 13, 14, 15, 16), (13, 17, 18, 19, 20))
_WORLD_SCALE_PAIRS = tuple(
    (first, second) for chain in _WORLD_SCALE_CHAINS for first, second in zip(chain, chain[1:])
)


def estimate_world_scale(points: np.ndarray, world: np.ndarray) -> ScaleEstimate | None:
    """Estimate local px/mm from projected hand bones and MediaPipe's metric landmarks."""
    if (
        points.shape != (21, 2) or world.shape != (21, 3)
        or not np.isfinite(points).all() or not np.isfinite(world).all()
    ):
        return None
    ratios = []
    for first, second in _WORLD_SCALE_PAIRS:
        image_length = float(np.linalg.norm(points[second] - points[first]))
        world_length_m = float(np.linalg.norm(world[second, :2] - world[first, :2]))
        if image_length >= 3 and world_length_m > 1e-6:
            ratios.append(image_length / (1000 * world_length_m))
    if len(ratios) < 3:
        return None

    values = np.asarray(ratios)
    median = float(np.median(values))
    if not isfinite(median) or median <= 0:
        return None
    spread = float(np.median(np.abs(values - median)) / median)
    return ScaleEstimate(
        median, "mediapipe_world_landmarks", landmark_pairs=len(ratios), relative_spread=spread,
    )


def load_image(source: bytes | Path | BinaryIO) -> Image.Image:
    if isinstance(source, bytes):
        size = len(source)
        source = BytesIO(source)
    elif isinstance(source, Path):
        size = source.stat().st_size
    else:
        size = source.seek(0, SEEK_END)
        source.seek(0)
    if size > MAX_IMAGE_BYTES:
        raise InvalidImage(IMAGE_SIZE_ERROR)
    try:
        with Image.open(source) as uploaded:
            if uploaded.width * uploaded.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("The image exceeds the 64 megapixel limit.")
            ImageOps.exif_transpose(uploaded, in_place=True)
            return uploaded.convert("RGB")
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


def inspect_pad(
    image: Image.Image, crop: tuple[float, float, float, float], scale_calibration: ScaleEstimate | None = None,
    *, contact_scan: bool = False,
) -> dict:
    area = image_area(image, crop)
    source = image.crop(area.bounds())
    gray = source.convert("L")
    previews, lighting = review_previews(source)
    result = {"analysis_area": asdict(area), "minimum_side_px": MIN_PAD_SIDE_PX,
              "review_previews": previews, "lighting": lighting}
    evidence = ridge_evidence(np.asarray(gray)) if min(gray.size) >= MIN_PAD_SIDE_PX else None
    result["source"] = {"ridge_evidence": evidence, "preview": previews.pop("original")}
    sharpened_evidence = ridge_evidence(np.asarray(sharpen_detail(gray))) if evidence is not None else None
    result["sharpened"] = {"ridge_evidence": sharpened_evidence, "preview": previews.pop("sharpened")}
    result["lighting_corrected"] = {"preview": previews.pop("lighting")}
    result["texture"] = scan_texture(
        gray, (area.x, area.y), include_spectrum=True,
        pixels_per_mm=scale_calibration.pixels_per_mm if scale_calibration is not None else None,
        scale_method=scale_calibration.method if scale_calibration is not None else None,
    )
    if scale_calibration is not None:
        ppi, method = 25.4 * scale_calibration.pixels_per_mm, scale_calibration.method
    elif contact_scan:
        ppi, method = scan_ppi(image), "scan_metadata"
    else:
        ppi, method = None, None
    if contact_scan:
        result["nfiq2"] = score_nfiq2(gray, ppi, method, capture="contact_scan")
    else:
        result["nfiq2"] = score_photo(gray, result["texture"]["spectral_quality"], ppi, method)
    result["enhancement_study"] = run_enhancement_study(gray, result["nfiq2"], ppi, method)
    result["best_result"] = best_processing(result)
    result["usefulness"] = selection(result)
    return result


def restore_rotated_hand(hand: DetectedHand, angle: int) -> DetectedHand:
    """Map image and metric landmark axes back to the original view."""
    def point(u, v):
        return (1 - v, u) if angle == 90 else (v, 1 - u) if angle == -90 else (1 - u, 1 - v)

    world = hand.world_landmarks
    if world is not None:
        world = tuple((-y, x, z) if angle == 90 else (y, -x, z) if angle == -90 else (-x, -y, z)
                      for x, y, z in world)
    return replace(hand, landmarks=tuple(point(u, v) for u, v in hand.landmarks), world_landmarks=world,
                   source=f"Rotated view ({angle:+d}° CCW)")


def analyze_image(
    image: Image.Image,
    detector: HandDetector,
    crop: tuple[float, float, float, float] | None = None,
    *,
    previews: bool = False,
    rotation_retry: Callable[[Image.Image], list[DetectedHand]] | None = None,
    all_rotations: bool = False,
    normalize_hand_surface: bool = False,
    pose_refiner: HandPoseRefiner | None = None,
    scale_calibration: ScaleEstimate | None = None,
    score_quality: bool = False,
) -> dict:
    area = image_area(image, crop)
    analysis_image = image.crop(area.bounds()) if crop is not None else image
    candidates = detector.detect(analysis_image)
    attempts = []
    if all_rotations and rotation_retry is not None:
        candidates = list(candidates)
        for angle, transpose in ((90, Image.Transpose.ROTATE_90), (-90, Image.Transpose.ROTATE_270),
                                 (180, Image.Transpose.ROTATE_180)):
            recovered = rotation_retry(analysis_image.transpose(transpose))
            added = 0
            for hand in recovered:
                restored = restore_rotated_hand(hand, angle)
                if not any(same_hand(restored, existing) for existing in candidates):
                    candidates.append(restored)
                    added += 1
            attempts.append({"rotation_deg_ccw": angle, "hands": len(recovered), "new_hands": added})
    hands = screen_candidates(
        candidates, analysis_image, area, previews, normalize_hand_surface, pose_refiner, scale_calibration,
    )
    if not all_rotations and not hands and rotation_retry is not None:
        for angle in (90, -90):
            transpose = Image.Transpose.ROTATE_90 if angle == 90 else Image.Transpose.ROTATE_270
            rotated = analysis_image.transpose(transpose)
            recovered = rotation_retry(rotated)
            restored = []
            for candidate in recovered:
                restored.append(restore_rotated_hand(candidate, angle))
            hands = screen_candidates(
                restored, analysis_image, area, previews, normalize_hand_surface, pose_refiner, scale_calibration,
            )
            attempts.append({"rotation_deg_ccw": angle, "hands": len(hands)})
            if hands:
                break
    if score_quality:
        for hand in hands:
            estimate = hand["scale_estimate"] or {}
            ppi = 25.4 * estimate["pixels_per_mm"] if "pixels_per_mm" in estimate else None
            for region in hand["regions"]:
                if region["kind"] == "fingertip":
                    region["nfiq2"] = score_fingertip(analysis_image, area, region, ppi, estimate.get("method"))
    outlined = [
        (region["tip_position"]["x"], region["tip_position"]["y"])
        for hand in hands for region in hand["regions"] if region.get("location") == "outlined"
    ]
    # Ridge texture without a finger outline stays a fallback for photos where the landmarks found no usable hand.
    texture_fallback = not outlined and (crop is not None or not any(hand["usable_for_roi"] for hand in hands))
    partial = partial_fingertips(
        analysis_image, area, previews, outlined, pose_refiner, texture_fallback, scale_calibration,
    )
    if score_quality:
        ppi = 25.4 * scale_calibration.pixels_per_mm if scale_calibration is not None else None
        method = scale_calibration.method if scale_calibration is not None else None
        for region in partial:
            region["nfiq2"] = score_fingertip(analysis_image, area, region, ppi, method)
    result = {
        "image": {"width": image.width, "height": image.height, "pixel_count": image.width * image.height},
        "mode": "selected_area" if crop is not None else "whole_image",
        "analysis_area": asdict(area),
        "status": "hands_detected" if hands else "no_hands_detected",
        "candidate_count": len(candidates),
        "rotation_attempts": attempts,
        "detection": asdict(detector.profile) if hasattr(detector, "profile") else None,
        "scale_calibration": scale_calibration.as_dict() if scale_calibration is not None else None,
        "hands": hands,
        "partial_fingertips": partial,
    }
    candidates = list(photo_candidates(result))
    for value in candidates:
        region = result["partial_fingertips"][value["partial_index"]] if "partial_index" in value else (
            result["hands"][value["hand_index"]]["regions"][value["region_index"]])
        region["geometry_eligible"] = assess_candidate(value)["geometry_eligible"]
    result["usefulness"] = summarize(
        candidates, complete=previews or score_quality,
        scope="selected_area" if crop is not None else "photo",
    )
    return result


def source_quality(image: Image.Image, area: Box, region: dict, ppi, scale_method) -> dict | None:
    """Reuse the source measurement, or measure the same inner polygon without previews."""
    quality = region.get("texture", {}).get("spectral_quality")
    if quality is None and region.get("source_crop") and region.get("alignment"):
        source = Box(**region["source_crop"])
        gray = image.crop((source.x - area.x, source.y - area.y,
                           source.right - area.x, source.bottom - area.y)).convert("L")
        aligned = region["alignment"]
        width, height = aligned["width"], aligned["height"]
        a, b, c, d, e, f = aligned["to_source"]
        inset = (1 - 1 / region["crop_scale"]) / 2
        left, right = width * inset, width * (1 - inset)
        top, bottom = height * inset, height * (1 - inset)
        inner = [(a * x + b * y + c, d * x + e * y + f)
                 for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))]
        quality = assess(np.asarray(gray), (source.x, source.y), inner,
                         ppi / 25.4 if ppi is not None else None, scale_method, details=False)
    if quality is not None:
        # Keep JSON small: patches and overlays already live under texture when requested.
        region["source_quality"] = {k: v for k, v in quality.items() if k not in ("patches", "support_overlay")}
        if region["source_quality"].get("pixels_per_mm") is not None:
            region["source_quality"]["pixels_per_mm"] = round(region["source_quality"]["pixels_per_mm"], 8)
    return quality


def score_fingertip(
    image: Image.Image, area: Box, region: dict, ppi: float | None, scale_method: str | None,
) -> dict:
    unscored = {"capture": "photo", "experimental": True}
    spectral = source_quality(image, area, region, ppi, scale_method)
    if region.get("location") == "estimated" or "alignment" not in region:
        reading = {**unscored, "status": "no_pad_crop"}
        if (scale_method == "mediapipe_world_landmarks" and ppi and region.get("name") in FINGERS
                and region.get("landmark_review_area")):
            reading["fallback_landmark_ppi"] = ppi
        return reading
    if "back_of_hand" in region.get("reasons", ()):
        return {**unscored, "status": "dorsal"}
    fallback_landmark_scale = (
        scale_method == "mediapipe_world_landmarks" and ppi
        and region.get("location") == "outlined" and region.get("name") in FINGERS
        and set(region.get("reasons", ())) <= {"pad_surface_uncertain", "no_ridge_evidence"}
    )
    # The transform maps the aligned source crop to image coordinates. Its full
    # footprint must be present so out-of-frame fill cannot enter the quality raster.
    aligned = region["alignment"]
    width, height = aligned["width"], aligned["height"]
    a, b, c, d, e, f = aligned["to_source"]
    if any(not (area.x <= a * x + b * y + c <= area.right and area.y <= d * x + e * y + f <= area.bottom)
           for x, y in ((0, 0), (width, 0), (width, height), (0, height))):
        return {**unscored, "status": "clipped"}
    raster = resample(image, (width, height), aligned["to_source"], area.bounds())
    native_size = (region["width_px"], region["height_px"])
    if spectral is None:
        spectral = {}
    if (not spectral.get("supported_spacing_px") and region.get("status") != "extracted"
            and not fallback_landmark_scale):
        reading = {**unscored, "status": "no_ridge_support"}
    else:
        reading = score_photo(raster, spectral, ppi, scale_method, native_size=native_size)
    if fallback_landmark_scale:
        reading["fallback_landmark_ppi"] = ppi
    return reading


def partial_fingertips(
    image: Image.Image, area: Box, previews: bool, outlined: list[tuple[float, float]],
    pose_refiner: HandPoseRefiner | None = None, texture_fallback: bool = True,
    scale_calibration: ScaleEstimate | None = None,
) -> list[dict]:
    regions = []
    offset = np.array([area.x, area.y])
    pixels_per_mm = scale_calibration.pixels_per_mm if scale_calibration is not None else None
    scale_method = scale_calibration.method if scale_calibration is not None else None

    for cap in finger_caps(image, pose_refiner):
        tip = cap.point + offset

        # The hand landmarks already traced this fingertip.
        if any(hypot(tip[0] - x, tip[1] - y) < .6 * cap.width for x, y in outlined):
            continue

        width, height = .62 * cap.width, .68 * cap.width
        reasons = ["partial_surface_unverified"]
        if cap.partial_pad:
            reasons.append("partial_pad_only")
        if min(width, height) < MIN_PAD_SIDE_PX:
            reasons.append("small_fingertip")
        region = extract_region(
            image, area.bounds(), f"Fingertip candidate {len(regions) + 1}",
            tip - CAP_PAD_CENTER * cap.width * cap.axis, cap.axis, width, height, reasons, previews, None,
            fingerprint=True, crop_scale=REGION_CROP_SCALE,
            pixels_per_mm=pixels_per_mm, scale_method=scale_method,
        )
        if "polygon" in region:
            region.update(location="outlined", location_source=cap.source,
                          tip_position={"x": round(float(tip[0]), 2), "y": round(float(tip[1]), 2)})
            regions.append(region)
    if not regions and texture_fallback:
        for patch in ridge_texture_patches(image):
            texture_center = patch.center + offset
            center, axis, width, height = texture_crop_geometry(image, patch)
            center += offset
            reasons = ["finger_shape_unverified", "partial_surface_unverified"]
            region = extract_region(
                image, area.bounds(), f"Ridge texture candidate {len(regions) + 1}",
                center, axis, width, height, reasons, previews, None,
                fingerprint=True, crop_scale=REGION_CROP_SCALE,
                pixels_per_mm=pixels_per_mm, scale_method=scale_method,
            )
            if "polygon" in region:
                region.update(
                    location="estimated", location_source="Ridge texture",
                    tip_position={"x": round(float(texture_center[0]), 2),
                                  "y": round(float(texture_center[1]), 2)},
                )
                regions.append(region)
    return regions


def screen_candidates(
    candidates: list[DetectedHand], image: Image.Image, area: Box, previews: bool, normalize_hand_surface: bool,
    pose_refiner: HandPoseRefiner | None, scale_calibration: ScaleEstimate | None = None,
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
            scale_calibration,
        )
        if hand is not None:
            hands.append(hand)
    return hands


def screen_hand(
    hand: DetectedHand, points: np.ndarray, neighbors: tuple[np.ndarray, ...], image: Image.Image,
    area: Box, previews: bool, normalize_hand_surface: bool, pose_refiner: HandPoseRefiner | None,
    pixels: np.ndarray | None, scale_calibration: ScaleEstimate | None,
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
    touches_edge = (
        min(xs) < area.x + 2
        or min(ys) < area.y + 2
        or max(xs) > area.right - 2
        or max(ys) > area.bottom - 2
    )

    wrist, index_knuckle, middle_knuckle, little_knuckle = (points[i] for i in (0, 5, 9, 17))
    palm_span = hypot(index_knuckle[0] - little_knuckle[0], index_knuckle[1] - little_knuckle[1])
    offset = np.array([area.x, area.y])
    sharpness = palm_sharpness(image, wrist - offset, middle_knuckle - offset, palm_span)
    surface = facing(points, hand.handedness)
    world = np.asarray(hand.world_landmarks) if hand.world_landmarks is not None else None
    if world is not None and (world.shape != (21, 3) or not np.isfinite(world).all()):
        world = None
    scale_estimate = scale_calibration or (
        estimate_world_scale(points, world) if world is not None else None
    )
    pixels_per_mm = scale_estimate.pixels_per_mm if scale_estimate is not None else None
    scale_method = scale_estimate.method if scale_estimate is not None else None
    projected = frontality(world)
    surface["frontality"] = round(projected, 3) if projected is not None else None
    regions = extract_regions(image, area.bounds(), points, palm_span, surface["view"], previews, world,
                              normalize_hand_surface=normalize_hand_surface, neighbors=neighbors,
                              pose_refiner=pose_refiner, image_pixels=pixels, pixels_per_mm=pixels_per_mm,
                              scale_method=scale_method)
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
        "scale_estimate": scale_estimate.as_dict() if scale_estimate is not None else None,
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
