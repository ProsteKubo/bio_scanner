"""Search local crops and assessment parameters around a selected fingertip."""

from dataclasses import astuple, dataclass, replace
from math import cos, isfinite, radians, sin
from threading import Event

import numpy as np
from PIL import Image

from bio_scanner.quality.enhancement import histogram_stretch, lighting_stages, ridge_local_contrast
from bio_scanner.quality.nfiq2 import NOMINAL_RIDGE_PERIOD_PX, TARGET_PPI, score, scoring_raster
from bio_scanner.core.regions import encode_preview, resample
from bio_scanner.quality.spectral import assess


# name, width factor, height factor, local offsets, rotation from the seed
CROPS = (
    ("Original", 1., 1., 0., 0., 0.),
    ("Tighter", .8, .8, 0., 0., 0.),
    ("25% larger", 1.25, 1.25, 0., 0., 0.),
    ("50% larger", 1.5, 1.5, 0., 0., 0.),
    ("Wider", 1.5, 1., 0., 0., 0.),
    ("Longer", 1., 1.5, 0., 0., 0.),
    ("Extended along axis", 1.25, 1.6, 0., .14, 0.),
    ("Across −", 1., 1., -.14, 0., 0.),
    ("Across +", 1., 1., .14, 0., 0.),
    ("Along −", 1., 1., 0., -.14, 0.),
    ("Along +", 1., 1., 0., .14, 0.),
    ("Rotate −12°", 1., 1., 0., 0., -12.),
    ("Rotate +12°", 1., 1., 0., 0., 12.),
    ("Rotate −25°", 1., 1., 0., 0., -25.),
    ("Rotate +25°", 1., 1., 0., 0., 25.),
)
PITCH_CROPS = {"Original", "Tighter", "25% larger", "50% larger", "Rotate −12°", "Rotate +12°", "Trimmed at edge"}


@dataclass(frozen=True)
class Crop:
    x: float
    y: float
    width: float
    height: float
    angle: float

    @property
    def axes(self) -> tuple[float, float]:
        angle = radians(self.angle)
        return cos(angle), sin(angle)

    @property
    def extents(self) -> tuple[float, float]:
        c, s = map(abs, self.axes)
        return (c * self.width + s * self.height) / 2, (s * self.width + c * self.height) / 2

    def point(self, u: float, v: float) -> tuple[float, float]:
        c, s = self.axes
        return self.x + c * u - s * v, self.y + s * u + c * v

    def polygon(self) -> list[tuple[float, float]]:
        w, h = self.width / 2, self.height / 2
        return [self.point(x, y) for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]

    def fit(self, size: tuple[int, int], *, keep_center: bool = False) -> "Crop":
        ex, ey = self.extents
        w, h = size
        if keep_center:
            scale = min(1., self.x / ex, (w - self.x) / ex, self.y / ey, (h - self.y) / ey)
            return replace(self, width=self.width * scale, height=self.height * scale)
        scale = min(1., w / (2 * ex), h / (2 * ey))
        ex, ey = ex * scale, ey * scale
        return Crop(min(max(self.x, ex), w - ex), min(max(self.y, ey), h - ey),
                    self.width * scale, self.height * scale, self.angle)

    def raster(self, image: Image.Image) -> Image.Image:
        factor = min(1., 1200 / max(self.width, self.height))
        width, height = max(1, round(self.width * factor)), max(1, round(self.height * factor))
        c, s = self.axes
        x, y = self.point(-self.width / 2, -self.height / 2)
        dx, dy = self.width / width, self.height / height
        transform = (c * dx, -s * dy, x, s * dx, c * dy, y)
        return resample(image, (width, height), transform, (0, 0, *image.size))


def validate_crop(crop: Crop, size: tuple[int, int]) -> Crop:
    if (not all(isfinite(value) for value in astuple(crop))
            or not (0 <= crop.x <= size[0] and 0 <= crop.y <= size[1])
            or not (8 <= crop.width <= 2 * size[0] and 8 <= crop.height <= 2 * size[1])
            or abs(crop.angle) > 360):
        raise ValueError("Select a crop at least 8 pixels wide and high with its center inside the image.")
    return crop.fit(size)


def search(image: Image.Image, seed: Crop, source_ppi: float | None = None,
           scale_method: str | None = None, *, capture: str = "photo", cancelled: Event | None = None) -> dict:
    validate_crop(seed, image.size)

    # A clipped seed is translated inward and can also be reduced around its
    # original center. Every attempted corner stays inside the photograph.
    variants = [(name, Crop(*seed.point(dx * seed.width, dy * seed.height),
                            width * seed.width, height * seed.height, seed.angle + angle))
                for name, width, height, dx, dy, angle in CROPS]
    if seed.fit(image.size) != seed:
        variants.insert(1, ("Trimmed at edge", seed.fit(image.size, keep_center=True)))
    attempts, seen = [], set()
    best = best_rank = best_raster = None
    seed_period = None
    for name, requested in variants:
        if cancelled is not None and cancelled.is_set():
            break
        if min(requested.width, requested.height) < 8:
            continue
        crop = requested.fit(image.size)
        key = tuple(round(value, 1) for value in astuple(crop))
        if key in seen:
            continue
        seen.add(key)
        raw = crop.raster(image).convert("L")
        spectral = assess(np.asarray(raw), (0, 0), None, None, None, details=False)
        reading = spectral.get("supported_spacing_px")
        period = reading["median"] * crop.width / raw.width if reading else None
        if name == "Original":
            seed_period = period
        support = spectral["supported_area_fraction"]
        # Compare scales against the same anchor measurement where available.
        anchor_period = seed_period or period
        landmark_scale = scale_method == "mediapipe_world_landmarks"
        measured = source_ppi is not None and not landmark_scale
        corrected = Image.fromarray(lighting_stages(np.asarray(raw))["lighting_stack"]) if capture == "photo" else None
        trials = [("Unenhanced", raw, NOMINAL_RIDGE_PERIOD_PX)]
        if corrected is not None:
            trials.append(("Lighting corrected", corrected, NOMINAL_RIDGE_PERIOD_PX))
            if reading:
                enhanced = Image.fromarray(ridge_local_contrast(np.asarray(raw), reading["median"]))
                trials.append(("Ridge-scale local contrast", enhanced, NOMINAL_RIDGE_PERIOD_PX))
            if landmark_scale and not reading:
                trials.append(("Histogram stretch", Image.fromarray(histogram_stretch(np.asarray(raw))), NOMINAL_RIDGE_PERIOD_PX))
            if not measured and name in PITCH_CROPS and (period or not landmark_scale):
                trials.extend(("Lighting corrected", corrected, pitch) for pitch in (8, 12))
        for processing, raster, pitch in trials:
            if cancelled is not None and cancelled.is_set():
                break
            ppi, method = source_ppi, scale_method
            if not measured and capture == "photo" and period and anchor_period:
                ppi, method = anchor_period * TARGET_PPI / pitch, "ridge_spacing"
            result = score(raster, ppi, method, capture=capture, native_size=(crop.width, crop.height))
            trial = {"id": len(attempts) + 1, "crop": name, "processing": processing,
                     "edge_adjusted": crop != requested or name == "Trimmed at edge",
                     "rotation_delta_deg": crop.angle - seed.angle, "supported_area_fraction": support,
                     "target_ridge_period_px": pitch if method == "ridge_spacing" else None, **result}
            attempts.append(trial)
            if trial["status"] == "scored":
                rank = (method != "mediapipe_world_landmarks", trial["score"], support, crop.width * crop.height)
                if best_rank is None or rank > best_rank:
                    best, best_rank = {
                        **trial,
                        "polygon": crop.polygon(),
                        "source_crop": {
                            "center_x_px": round(crop.x, 3),
                            "center_y_px": round(crop.y, 3),
                            "width_px": round(crop.width, 3),
                            "height_px": round(crop.height, 3),
                            "angle_deg": round(crop.angle, 3),
                        },
                    }, rank
                    best_raster = raster
    if best is not None:
        best["preview"] = encode_preview(scoring_raster(best_raster, tuple(best["input_size_px"])),
                                         lossless=True, max_side=999)
    return {"attempts": attempts, "best": best, "scored": sum(row["status"] == "scored" for row in attempts),
            "experimental": capture == "photo"}
