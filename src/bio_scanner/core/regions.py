import base64
from io import BytesIO
from math import atan2, ceil, degrees, floor, hypot

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from bio_scanner.quality.enhancement import lighting_readout, lighting_stages
from bio_scanner.core.fingertips import (
    FINGERS, MIN_PAD_SIDE_PX, contour_pad, frontality, near_another_hand, pad_geometry_reasons, ridge_evidence,
)
from bio_scanner.core.hand_pose import HandPoseRefiner
from bio_scanner.quality.texture import flatten_lighting, scan_texture


MIN_REGION_COVERAGE = 0.85
MIN_PALM_SPAN_PX = 24.0
MIN_SHARPNESS = 12.0
PALM_CANVAS = 160
FINGER_CANVAS = 96
REGION_CROP_SCALE = 1.20


def encode_preview(image: Image.Image, *, lossless: bool = False, max_side: int = 280) -> str:
    display = image.copy()
    display.thumbnail((max_side, max_side))
    encoded = BytesIO()
    if lossless:
        display.save(encoded, "PNG")
    else:
        display.save(encoded, "JPEG", quality=88)
    kind = "png" if lossless else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(encoded.getvalue()).decode("ascii")


def sharpen_detail(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=100, threshold=2))


def review_previews(source: Image.Image) -> tuple[dict[str, str], dict]:
    # Bound the display rasters independently of the native-pixel measurements.
    if max(source.size) > 768:
        source = source.copy()
        source.thumbnail((768, 768), Image.Resampling.LANCZOS)
    gray = source.convert("L")
    luminance = np.asarray(gray)
    previews = {
        "original": encode_preview(source, lossless=True, max_side=768),
        "gray": encode_preview(gray, lossless=True, max_side=768),
        "lighting": encode_preview(flatten_lighting(gray), lossless=True, max_side=768),
        "contrast": encode_preview(ImageOps.autocontrast(gray, cutoff=1), lossless=True, max_side=768),
        "sharpened": encode_preview(sharpen_detail(gray), lossless=True, max_side=768),
    }
    for name, raster in lighting_stages(luminance).items():
        previews[name] = encode_preview(Image.fromarray(raster), lossless=True, max_side=768)
    return previews, lighting_readout(luminance)


def affine(origin: np.ndarray, right: np.ndarray, down: np.ndarray) -> tuple[float, ...]:
    return tuple(float(value) for value in (right[0], down[0], origin[0], right[1], down[1], origin[1]))


def resample(image: Image.Image, size: tuple[int, int], to_source: tuple[float, ...],
             area: tuple[int, int, int, int]) -> Image.Image:
    a, b, x, d, e, y = to_source
    return image.transform(
        size, Image.Transform.AFFINE, (a, b, x - area[0], d, e, y - area[1]),
        Image.Resampling.BILINEAR,
    )


def normalize_region(
    image: Image.Image, area: tuple[int, int, int, int], origin: np.ndarray,
    right: np.ndarray, down: np.ndarray, width: float, height: float, canvas: int, previews: bool,
) -> dict:
    inset = round(canvas * 0.06)
    scale = (canvas - 2 * inset) / max(width, height)
    content_width, content_height = width * scale, height * scale
    left, top = (canvas - content_width) / 2, (canvas - content_height) / 2
    pixel_right, pixel_down = right / scale, down / scale
    normalized_origin = origin - left * pixel_right - top * pixel_down
    transform = affine(normalized_origin, pixel_right, pixel_down)
    normalized = {
        "width": canvas, "height": canvas, "mode": "grayscale", "scale": round(scale, 6),
        "content_box": {"x": round(left, 4), "y": round(top, 4),
                        "width": round(content_width, 4), "height": round(content_height, 4)},
        "to_source": transform,
        "source_pixels_per_output_pixel": round(1 / scale, 6),
    }
    if previews:
        axis = np.arange(canvas) + 0.5
        x, y = np.meshgrid(axis, axis)
        px = normalized_origin[0] + x * pixel_right[0] + y * pixel_down[0]
        py = normalized_origin[1] + x * pixel_right[1] + y * pixel_down[1]
        valid = (
            (x >= left) & (x < left + content_width) & (y >= top) & (y < top + content_height)
            & (px >= area[0]) & (px < area[2]) & (py >= area[1]) & (py < area[3])
        )
        mask = Image.fromarray(valid.astype(np.uint8) * 255)
        gray = resample(image, (canvas, canvas), transform, area).convert("L")
        raster = Image.composite(gray, Image.new("L", gray.size), mask)
        raster.putalpha(mask)
        normalized["preview"] = encode_preview(raster, lossless=True)
    return normalized


def facing(points: np.ndarray, handedness: str | None) -> dict:
    wrist, index, little = points[[0, 5, 17]]
    across = little - index
    along = (index + little) / 2 - wrist
    cross = along[0] * across[1] - along[1] * across[0]
    # Cross product in image coordinates, whose y axis points down.
    span, length = hypot(*across), hypot(*along)
    frontal = abs(cross) / max(1, span * length)
    width_ratio = span / max(1, length)
    if frontal < 0.30 or width_ratio < 0.30 or handedness not in ("Left", "Right"):
        view = "unknown"
    else:
        view = "palmar" if (cross > 0) == (handedness == "Left") else "dorsal"
    return {"view": view, "axis_separation": round(frontal, 3), "width_to_length": round(width_ratio, 3)}


def detail(pixels: np.ndarray) -> float:
    laplacian = (
        pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2]
        + pixels[1:-1, 2:] - 4 * pixels[1:-1, 1:-1]
    )
    return float(np.var(laplacian))


def physical_size(width: float, height: float, pixels_per_mm: float, scale_method: str) -> dict:
    return {
        "width_mm": round(width / pixels_per_mm, 2),
        "height_mm": round(height / pixels_per_mm, 2),
        "area_mm2": round(width * height / pixels_per_mm**2, 2),
        "method": scale_method,
    }


def raster_geometry(area, center, axis_right, axis_down, width, height):
    horizontal, vertical = axis_right * width, axis_down * height
    origin = center - (horizontal + vertical) / 2
    corners = (origin, origin + horizontal, origin + horizontal + vertical, origin + vertical)
    size = (max(1, round(width)), max(1, round(height)))
    # Bound the diagnostic raster for oversized photos while reporting source dimensions.
    factor = min(1, 1200 / max(size))
    output_size = tuple(max(1, round(pixels * factor)) for pixels in size)
    if all(area[0] <= x <= area[2] and area[1] <= y <= area[3] for x, y in corners):
        coverage = 1.0
    else:
        x = (np.arange(output_size[0]) + 0.5)[None, :] / output_size[0]
        y = (np.arange(output_size[1]) + 0.5)[:, None] / output_size[1]
        px = origin[0] + x * horizontal[0] + y * vertical[0]
        py = origin[1] + x * horizontal[1] + y * vertical[1]
        coverage = float(np.mean((px >= area[0]) & (py >= area[1]) & (px < area[2]) & (py < area[3])))
    transform = affine(origin, horizontal / output_size[0], vertical / output_size[1])
    return corners, output_size, coverage, transform


def extract_region(
    image: Image.Image, area: tuple[int, int, int, int], name: str, center: np.ndarray,
    axis_up: np.ndarray, width: float, height: float, reasons: list[str], previews: bool,
    canvas: int | None, *, fingerprint: bool = False, crop_scale: float = 1.0,
    pixels_per_mm: float | None = None,
    scale_method: str | None = None,
) -> dict:
    axis_right = np.array([-axis_up[1], axis_up[0]])
    axes = area, center, axis_right, -axis_up
    inner = raster_geometry(*axes, width, height)
    inner_points, inner_size, inner_coverage, inner_transform = inner
    quality_area = {"width_px": round(width, 2), "height_px": round(height, 2),
                    "coverage": round(inner_coverage, 3), "pixel_area_px2": round(width * height)}
    if pixels_per_mm is not None:
        quality_area["physical_size_mm"] = physical_size(
            width, height, pixels_per_mm, scale_method or "provided_scale",
        )
    width, height = width * crop_scale, height * crop_scale
    points, output_size, coverage, transform = inner if crop_scale == 1 else raster_geometry(*axes, width, height)
    if inner_coverage < (0.99 if fingerprint else MIN_REGION_COVERAGE):
        reasons.append("outside_analysis_area")
    result = {
        "name": name,
        "kind": "fingertip" if fingerprint else "hand_surface",
        "polygon": [{"x": round(float(px), 2), "y": round(float(py), 2)} for px, py in points],
        "width_px": round(width, 2), "height_px": round(height, 2),
        "source_pixel_area_px2": round(width * height),
        "coverage": round(coverage, 3), "crop_scale": crop_scale, "quality_area": quality_area,
        "sharpness": None, "contrast": None,
        "reasons": reasons,
    }
    if pixels_per_mm is not None:
        result["physical_size_mm"] = physical_size(
            width, height, pixels_per_mm, scale_method or "provided_scale",
        )
    if coverage == 0:
        result["status"] = "blocked" if fingerprint else "unavailable"
        result.pop("polygon")
        return result

    xs, ys = zip(*points)
    left, top = max(area[0], floor(min(xs))), max(area[1], floor(min(ys)))
    right, bottom = min(area[2], ceil(max(xs))), min(area[3], ceil(max(ys)))
    if inner_coverage == 1 and min(inner_size) >= 5:
        inner_raster = resample(image, inner_size, inner_transform, area)
        pixels = np.asarray(inner_raster.convert("L"), dtype=np.float32)
        result["sharpness"] = round(detail(pixels), 2)
        result["contrast"] = round(float(np.percentile(pixels, 90) - np.percentile(pixels, 10)), 2)
        if fingerprint and not reasons:
            result["ridge_evidence"] = ridge_evidence(pixels)
    if fingerprint and not reasons and not result.get("ridge_evidence", {}).get("detected"):
        result["reasons"].append("no_ridge_evidence")
    if fingerprint and name == "Thumb" and not reasons:
        evidence = result["ridge_evidence"]
        if evidence["supporting_windows"] < 2 or evidence["band_contrast"] < 3.0 or evidence["concentration"] < .64:
            result["reasons"].append("thumb_pad_orientation_unverified")

    result["source_crop"] = {"x": left, "y": top, "width": right - left, "height": bottom - top}
    result["alignment"] = {
        "width": output_size[0], "height": output_size[1],
        "pixel_count": output_size[0] * output_size[1],
        "rotation_deg_ccw": round(degrees(atan2(axis_up[0], -axis_up[1])), 2),
        "to_source": transform,
    }
    if canvas is not None and (not fingerprint or not reasons):
        result["normalization"] = normalize_region(
            image, area, points[0], axis_right, -axis_up, width, height, canvas, previews,
        )
    if previews:
        source = image.crop((left - area[0], top - area[1], right - area[0], bottom - area[1]))
        if fingerprint or name == "Palm":
            result["texture"] = scan_texture(
                source, (left, top), polygon=inner_points, include_spectrum=True,
                pixels_per_mm=pixels_per_mm, scale_method=scale_method,
            )
            previews_by_step, result["lighting"] = review_previews(source)
            result["source_crop"]["preview"] = previews_by_step.pop("original")
            result["review_previews"] = previews_by_step
        else:
            result["source_crop"]["preview"] = encode_preview(source, lossless=True)
        raster = resample(image, output_size, transform, area)
        result["preview"] = encode_preview(raster, lossless=fingerprint)
        if fingerprint:
            result["sharpened"] = {"preview": encode_preview(sharpen_detail(raster), lossless=True)}
    result["status"] = ("blocked" if fingerprint else "review") if reasons else "extracted"
    return result


def extract_regions(
    image: Image.Image, area: tuple[int, int, int, int], points: np.ndarray,
    span: float, view: str, previews: bool, world: np.ndarray | None = None, *,
    normalize_hand_surface: bool = False,
    neighbors: tuple[np.ndarray, ...] = (),
    pose_refiner: HandPoseRefiner | None = None,
    image_pixels: np.ndarray | None = None,
    pixels_per_mm: float | None = None,
    scale_method: str | None = None,
) -> list[dict]:
    wrist, middle = points[[0, 9]]
    palm_axis = middle - wrist
    palm_length = hypot(*palm_axis)
    if min(palm_length, span) < 1:
        return []
    palm_reasons = []
    if span < MIN_PALM_SPAN_PX:
        palm_reasons.append("small_palm_span")
    if view == "unknown":
        palm_reasons.append("unknown_surface")
    regions = [extract_region(
        image, area, "Palm" if view != "dorsal" else "Back of hand",
        wrist + 0.56 * palm_axis, palm_axis / palm_length, 0.74 * span, 0.68 * palm_length,
        palm_reasons, previews, PALM_CANVAS if normalize_hand_surface else None,
        crop_scale=1.0 if normalize_hand_surface else REGION_CROP_SCALE,
        pixels_per_mm=pixels_per_mm, scale_method=scale_method,
    )]
    palm_frontal = frontality(world)
    offset = np.array(area[:2])
    local_points = points - offset
    if image_pixels is None:
        image_pixels = np.asarray(image)
    pose = pose_refiner.predict(image, local_points) if pose_refiner is not None else None

    def trace(joint: np.ndarray, tip: np.ndarray):
        length = hypot(*(tip - joint))
        if length < 4:
            return None
        prior_width = min(1.22 * length, max(0.23 * span, 0.62 * length))
        return contour_pad(image_pixels, joint, tip, prior_width)

    def strength(candidate):
        if candidate is None:
            return 0.
        edges = candidate[3]
        return min(edges["left_edge_contrast"], edges["right_edge_contrast"], edges["tip_edge_contrast"])

    for finger, tip_index in zip(FINGERS, range(4, 21, 4), strict=True):
        joint, tip = local_points[tip_index - 1:tip_index + 1]
        traced = trace(joint, tip)
        source = "MediaPipe"
        if pose is not None:
            start = tip_index - 2
            alternate_joint, alternate_tip = pose.points[tip_index - 1:tip_index + 1]
            alternate_length = hypot(*(alternate_tip - alternate_joint))
            shift = hypot(*(alternate_tip - tip))
            if (
                min(pose.scores[tip_index - 1:tip_index + 1]) >= .27
                and shift <= max(1.35 * max(alternate_length, hypot(*(tip - joint))), .25 * span, 6.)
            ):
                alternate = trace(alternate_joint, alternate_tip)
                if strength(alternate) > 1.35 * strength(traced) or (not traced and not alternate):
                    joint, tip = alternate_joint, alternate_tip
                    traced = alternate
                    source = "RTMPose"
        direction = tip - joint
        length = hypot(*direction)
        current_points = points.copy()
        current_points[tip_index - 1:tip_index + 1] = joint + offset, tip + offset
        if source == "RTMPose":
            current_points[tip_index - 2] = pose.points[start] + offset
        reasons = pad_geometry_reasons(finger, tip_index, view, current_points, world, palm_frontal, palm_axis)
        if near_another_hand(tip + offset, length, neighbors):
            reasons.append("other_hand_overlap")
        if any(x < 2 or y < 2 or x >= image.width - 2 or y >= image.height - 2
               for x, y in (joint, tip)):
            reasons.append("outside_analysis_area")
        candidate = {
            "name": finger, "kind": "fingertip", "status": "blocked", "reasons": reasons,
            "distal_length_px": round(length, 2), "location": "estimated", "location_source": source,
            "tip_position": {"x": round(float(tip[0] + offset[0]), 2), "y": round(float(tip[1] + offset[1]), 2)},
        }
        if traced is None or "other_hand_overlap" in reasons or "tips_overlap" in reasons:
            if traced is None:
                reasons.append("pad_outline_unconfirmed")
            if 0.60 * length < MIN_PAD_SIDE_PX:
                reasons.append("small_fingertip")
            if length >= 16 and "outside_analysis_area" not in reasons:
                # The outline is ambiguous. Offer a source-pixel selection for human inspection.
                center = joint + .65 * direction
                radius = min(.32 * length, .12 * span)
                x0, y0 = np.maximum(0, np.floor(center - radius)).astype(int)
                x1, y1 = np.minimum(image.size, np.ceil(center + radius)).astype(int)
                if min(x1 - x0, y1 - y0) >= 8:
                    review = {"x": int(x0 + area[0]), "y": int(y0 + area[1]),
                              "width": int(x1 - x0), "height": int(y1 - y0)}
                    if previews:
                        review["preview"] = encode_preview(image.crop((x0, y0, x1, y1)))
                    candidate["landmark_review_area"] = review
            regions.append(candidate)
            continue
        center, width, height, contour = traced
        if min(width, height) < MIN_PAD_SIDE_PX:
            reasons.append("small_fingertip")
        region = extract_region(
            image, area, finger, center + offset, direction / length,
            width, height, reasons, previews, FINGER_CANVAS, fingerprint=True, crop_scale=REGION_CROP_SCALE,
            pixels_per_mm=pixels_per_mm, scale_method=scale_method,
        )
        region["contour"] = contour
        region["distal_length_px"] = candidate["distal_length_px"]
        cap = joint + direction / length * (length + contour["tip_refinement_px"])
        across = np.array([-direction[1], direction[0]]) / length
        cap += across * np.dot(center - joint, across) + offset
        region["tip_position"] = {"x": round(float(cap[0]), 2), "y": round(float(cap[1]), 2)}
        region["location"] = "outlined" if "polygon" in region else "estimated"
        region["location_source"] = source
        regions.append(region)
    return regions
