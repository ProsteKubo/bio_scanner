"""Separate capture lighting from digital preprocessing in fixed-crop experiments."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image

from bio_scanner.evaluation.alignment_benchmark import boxes_from
from bio_scanner.evaluation.benchmark import samples_in
from bio_scanner.core.detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from bio_scanner.quality.enhancement import as_gray, lighting_stages, ridge_local_contrast, unsharp_mask
from bio_scanner.quality.enhancement_study import _compare_variant, _window_comparison
from bio_scanner.evaluation.evaluate_hagrid import compare_boxes
from bio_scanner.evaluation.hagrid_showcase import write_report
from bio_scanner.evaluation.lighting_audit import PHONE_CROP, simulate_light
from bio_scanner.quality.nfiq2 import NOMINAL_RIDGE_PERIOD_PX, TARGET_PPI, score
from bio_scanner.core.pipeline import analyze_image, load_image
from bio_scanner.quality.spectral import assess
from bio_scanner.evaluation.texture_audit import MEDAL, RECTANGLES, selected


def angle_sweep():
    """Lambertian sinusoidal relief. Compare the known fundamental at equal mean intensity."""
    _, x = np.indices((128, 128))
    phase = 2 * np.pi * x / 8
    slope = .35 * np.cos(phase)
    norm = np.sqrt(1 + slope**2)
    noise = np.random.default_rng(41).normal(0, 2, x.shape)
    rows = []
    for tilt in (0, 20, 40, 60):
        for azimuth in (0, 45, 90):
            theta, phi = np.deg2rad([tilt, azimuth])
            diffuse = np.maximum(0, (np.cos(theta) - slope * np.sin(theta) * np.cos(phi)) / norm)
            image = as_gray(128 + 100 * (diffuse - diffuse.mean()) + noise)
            amplitude = 2 * abs(np.mean(image * np.exp(-1j * phase)))
            rows.append({"tilt_from_surface_normal_deg": tilt, "azimuth_from_across_ridges_deg": azimuth,
                         "fundamental_amplitude_gray_levels": round(float(amplitude), 3)})
    return rows


def spectral(gray):
    return assess(gray, (0, 0), None, None, None, details=False)


def crop_trial(observed, anchor, reference):
    quality = spectral(observed)
    spacing = quality.get("supported_spacing_px")
    stages = lighting_stages(observed)
    sharp = unsharp_mask(observed)
    variants = {"raw": observed, "sharpen": sharp, "lighting_before_sharpen": stages["local_contrast"],
                "lighting_after_sharpen": stages["lighting_stack"]}
    if spacing:
        period = spacing["median"]
        variants["ridge_contrast"] = ridge_local_contrast(observed, period)
        variants["sharpen_then_ridge_contrast"] = ridge_local_contrast(sharp, period)
    outcomes = {}
    for name, raster in variants.items():
        match = _compare_variant(raster, reference)
        # Use the clean crop's scale in every simulated condition. The ridge-aware
        # filter still needs its own evidence in the observed (degraded) source.
        reading = score(Image.fromarray(raster), anchor, "ridge_spacing")
        if reading["status"] in ("engine_error", "unavailable"):
            raise RuntimeError(f"NFIQ 2 failed: {reading}")
        outcomes[name] = {"status": reading["status"], "score": reading.get("score"),
                          "matched": match["matched_source_windows"], "windows": match["source_reference_windows"]}
    return {"raw_support": quality["supported_area_fraction"], "clipped_fraction": float(np.mean(observed == 255)),
            "anchor_ppi": anchor, "methods": outcomes}


def reference_setup(gray):
    quality = spectral(gray)
    spacing = quality.get("supported_spacing_px")
    anchor = spacing["median"] * TARGET_PPI / NOMINAL_RIDGE_PERIOD_PX if spacing else None
    return anchor, _window_comparison(gray, quality)


def capture_trials(root):
    rows = []
    folder = root / "fingerprint-reference-full"
    subjects = {}
    for row in sorted(samples_in(root, folder.name), key=lambda r: r["id"]):
        if row["group"] == "Contactless raw frame" and row["split"] == "holdout":
            subjects.setdefault(row["subject"], row)
    for i, sample in enumerate(subjects.values()):
        crop, _ = selected(load_image(folder / sample["file"]), sample["texture_crop"])
        anchor, reference = reference_setup(np.asarray(crop.convert("L")))
        for condition in ("original", "shadow", "deep_shadow", "glare"):
            changed = simulate_light(np.asarray(crop), condition, 41 + i)
            gray = np.asarray(Image.fromarray(changed).convert("L"))
            rows.append({"group": "controlled", "sample": sample["id"], "condition": condition,
                         **crop_trial(gray, anchor, reference)})
    for path in sorted((root / "pad-audit" / "fnf").glob("*.png")):
        crop, _ = selected(load_image(path), PHONE_CROP)
        gray = np.asarray(crop.convert("L"))
        rows.append({"group": "phone", "sample": path.stem.split("_")[0],
                     "condition": "flash" if path.stem.endswith("_flash") else "no_flash",
                     **crop_trial(gray, *reference_setup(gray))})
    for label, rectangle in RECTANGLES:
        crop, _ = selected(load_image(root / MEDAL), rectangle)
        gray = np.asarray(crop.convert("L"))
        rows.append({"group": "medal", "sample": label, "condition": "original",
                     **crop_trial(gray, *reference_setup(gray))})
    return rows


def detection_trial(root):
    detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)
    rows = []
    try:
        for sample in samples_in(root, "open-images-native"):
            if sample["split"] != "development":
                continue
            image = load_image(root / "open-images-native" / sample["file"])
            gray = np.asarray(image.convert("L"))
            # Add only the luminance change to the three channels, keeping geometry fixed.
            delta = unsharp_mask(gray).astype(np.int16) - gray
            processed = Image.fromarray(as_gray(np.asarray(image).astype(np.int16) + delta[..., None]))
            for name, view in (("original", image), ("sharpen", processed)):
                predictions = boxes_from(analyze_image(view, detector))
                misses, extras = compare_boxes(sample["boxes"], predictions)
                rows.append({"sample": sample["id"], "method": name, "matched": len(sample["boxes"]) - len(misses),
                             "missed": len(misses), "unmatched_predictions": len(extras)})
    finally:
        detector.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/light-direction-audit.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    crops = capture_trials(args.data)
    detection = detection_trial(args.data)
    totals = {}
    for row in detection:
        totals.setdefault(row["method"], Counter()).update({k: row[k] for k in ("matched", "missed", "unmatched_predictions")})
    summary = {}
    for condition in ("original", "shadow", "deep_shadow", "glare"):
        cases = [r for r in crops if r["group"] == "controlled" and r["condition"] == condition]
        summary[condition] = {}
        for method in ("raw", "sharpen", "lighting_before_sharpen", "lighting_after_sharpen",
                       "ridge_contrast", "sharpen_then_ridge_contrast"):
            outcomes = [r["methods"][method] for r in cases if method in r["methods"]]
            scores = [r["score"] for r in outcomes if r["score"] is not None]
            summary[condition][method] = {"scored": len(scores), "cases": len(cases),
                                          "median_score": median(scores) if scores else None,
                                          "matched": sum(r["matched"] for r in outcomes),
                                          "windows": sum(r["methods"]["raw"]["windows"] for r in cases)}
    write_report(args.output, {"angle_model": angle_sweep(), "controlled_summary": summary,
                               "crops": crops, "detection_totals": totals, "detection": detection})


if __name__ == "__main__":
    main()
