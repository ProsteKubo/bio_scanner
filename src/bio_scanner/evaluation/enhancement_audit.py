"""Compare enhancement methods against known ridges under controlled degradation."""

import argparse
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from bio_scanner.evaluation.benchmark import samples_in
from bio_scanner.quality.enhancement_study import _iter_variants, run_enhancement_study
from bio_scanner.evaluation.lighting_audit import CROP, reference_match, simulate_light
from bio_scanner.core.pipeline import load_image
from bio_scanner.quality.spectral import assess, measure
from bio_scanner.evaluation.texture_audit import MEDAL, RECTANGLES, selected


REFERENCE_LIMIT = 6
PATCHES_PER_REFERENCE = 3
DEGRADATIONS = {
    "blur_sigma_px": (1., 2., 3., 4., 5., 6.),
    "resolution_scale": (.75, .5, .25, .125, .0625),
    "jpeg_quality": (70, 50, 30, 20, 10),
    "skin_smoothing_sigma": (4, 8, 16, 32),
    "unsharp_percent": (50, 100, 200, 400),
    "illumination": ("shadow", "warm", "deep_shadow", "glare"),
}
MATCH_THRESHOLD = .5


def gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"))


def _degraded_crops(image: Image.Image, sample_index: int):
    for sigma in DEGRADATIONS["blur_sigma_px"]:
        yield "blur_sigma_px", sigma, gray(image.filter(ImageFilter.GaussianBlur(sigma)))
    for factor in DEGRADATIONS["resolution_scale"]:
        size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        downsampled = image.resize(size, Image.Resampling.LANCZOS)
        yield "resolution_scale", factor, gray(downsampled.resize(image.size, Image.Resampling.LANCZOS))
    for quality in DEGRADATIONS["jpeg_quality"]:
        encoded = BytesIO()
        image.save(encoded, "JPEG", quality=quality)
        encoded.seek(0)
        with Image.open(encoded) as compressed:
            yield "jpeg_quality", quality, gray(compressed)
    source = gray(image)
    for sigma in DEGRADATIONS["skin_smoothing_sigma"]:
        yield "skin_smoothing_sigma", sigma, cv2.bilateralFilter(source, 9, sigma, 4.)
    for amount in DEGRADATIONS["unsharp_percent"]:
        yield "unsharp_percent", amount, gray(image.filter(ImageFilter.UnsharpMask(2, amount, 0)))
    rgb = np.asarray(image.convert("RGB"))
    for condition in DEGRADATIONS["illumination"]:
        changed = simulate_light(rgb, condition, 41 + sample_index)
        yield "illumination", condition, gray(Image.fromarray(changed))


def _rate(matches: list[bool], applicable: list[bool]) -> dict:
    return {
        "windows": len(matches),
        "applicable_windows": sum(applicable),
        "matches": sum(matches),
        "match_rate": round(sum(matches) / len(matches), 4) if matches else None,
    }


def _threshold(levels, rates: dict, family: str) -> dict:
    if family == "illumination":
        return {
            "criterion": f"at least {MATCH_THRESHOLD:.0%} of fixed source windows match their clean reference",
            "level": None,
        }
    supported = [level for level in levels if rates.get(str(level), {}).get("match_rate", 0) >= MATCH_THRESHOLD]
    level = None
    if supported:
        level = min(supported) if family in ("resolution_scale", "jpeg_quality") else max(supported)
    return {
        "criterion": f"at least {MATCH_THRESHOLD:.0%} of fixed source windows match their clean reference",
        "level": level,
    }


def audit_references(data: Path) -> dict:
    records = [
        row for row in samples_in(data, "fingerprint-reference")
        if row.get("group") == "Contactless raw frame"
    ]
    references, subjects = [], set()
    for row in records:
        if row.get("subject") in subjects:
            continue
        references.append(row)
        subjects.add(row.get("subject"))
        if len(references) == REFERENCE_LIMIT:
            break
    if not references:
        raise ValueError("Controlled contactless reference images are required.")

    matches = defaultdict(list)
    applicability = defaultdict(list)
    method_scale_kinds = {}
    source_windows = 0
    for sample_index, row in enumerate(references):
        image = load_image(data / "fingerprint-reference" / row["file"])
        crop, _ = selected(image, CROP)
        source = gray(crop)
        source_quality = assess(source, (0, 0), None, None, None, details=False)
        patches = [item for item in source_quality["patches"] if item["status"] == "supported"]
        for patch in patches[:PATCHES_PER_REFERENCE]:
            x, y, size = patch["x"], patch["y"], patch["size_px"]
            original = source[y:y + size, x:x + size]
            peak = measure(original.astype(np.float32))
            if not peak["passed"]:
                continue
            source_windows += 1
            for family, level, degraded in _degraded_crops(crop, sample_index):
                window = degraded[y:y + size, x:x + size]
                matches[(family, str(level), "raw")].append(
                    reference_match(original, window, peak)["matches_reference"],
                )
                degraded_peak = measure(window.astype(np.float32))
                ridge = (
                    (float(degraded_peak["angle"]), 1 / float(degraded_peak["frequency"]))
                    if degraded_peak["passed"] and degraded_peak["frequency"] is not None else None
                )
                for name, output, scale_kind in _iter_variants(window, ridge):
                    method_scale_kinds[name] = scale_kind
                    if scale_kind == "needs-source-ridge":
                        matches[(family, str(level), name)].append(False)
                        applicability[(family, str(level), name)].append(False)
                        continue
                    if output is None or scale_kind != "same-scale":
                        continue
                    matches[(family, str(level), name)].append(
                        reference_match(original, output, peak)["matches_reference"],
                    )
                    applicability[(family, str(level), name)].append(True)

    rates = defaultdict(dict)
    methods = {"raw", *method_scale_kinds}
    for (family, level, method), values in matches.items():
        rates[family].setdefault(method, {})[level] = _rate(
            values, applicability[(family, level, method)] or [True] * len(values),
        )
    thresholds = {}
    for family, levels in DEGRADATIONS.items():
        thresholds[family] = {}
        for method in sorted(methods):
            curve = rates[family].get(method, {})
            thresholds[family][method] = {
                **_threshold(levels, curve, family),
                "curve": curve,
            }
    return {
        "reference_set": "Controlled contactless fingerprint crops",
        "samples": [row["file"] for row in references],
        "sample_count": len(references),
        "supported_source_windows": source_windows,
        "degradations": DEGRADATIONS,
        "threshold_match_rate": MATCH_THRESHOLD,
        "thresholds": thresholds,
        "non_comparable_methods": {
            name: "Output changes the source pixel grid; not included in source-scale ridge thresholds."
            for name, scale_kind in method_scale_kinds.items()
            if scale_kind in ("resampled", "super-resolution")
        },
        "unavailable_methods": {
            name: "Pretrained model was not installed."
            for name, scale_kind in method_scale_kinds.items() if scale_kind == "model-unavailable"
        },
        "interpretation": (
            "A match requires the output to pass the ridge-repeat test and stay close to the clean source "
            "in band-pass correlation, spacing, and direction. This measures survival of known texture, "
            "not recovery of lost information or general in-the-wild accuracy. Source-guided methods estimate "
            "their parameters from each degraded local window; when that window no longer passes the local "
            "ridge test, it counts as not applicable and as a miss for the practical threshold."
        ),
    }


def audit_controls(data: Path) -> dict:
    image = load_image(data / MEDAL)
    controls = {}
    for label, rectangle in RECTANGLES:
        crop, _ = selected(image, rectangle)
        study = run_enhancement_study(crop, {"status": "needs_scale"}, None, None)
        source_quality = study["source_quality"]
        controls[label] = {
            "source_status": source_quality["status"],
            "source_supported_windows": source_quality["corroborated_windows"],
            "source_unconfirmed_windows": sum(patch["status"] == "unconfirmed"
                                              for patch in source_quality["patches"]),
            "possible_new_structure_methods": [
                method["id"] for method in study["methods"]
                if method.get("comparison", {}).get("preservation") == "possible-new-structure"
            ],
        }
    return controls


def audit(data: Path) -> dict:
    references = audit_references(data)
    controls = audit_controls(data)
    return {"references": references, "medal_controls": controls}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/enhancement-audit.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit(args.data), indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
