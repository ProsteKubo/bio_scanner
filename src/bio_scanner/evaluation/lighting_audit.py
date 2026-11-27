"""Build a local lighting gallery and check enhancement against registered source crops."""

import argparse
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image

from bio_scanner.evaluation.benchmark import samples_in
from bio_scanner.datasets.download_benchmarks import write_manifest
from bio_scanner.quality.enhancement import as_gray, lighting_readout, lighting_stages
from bio_scanner.core.pipeline import load_image
from bio_scanner.quality.spectral import assess, axial_delta, measure
from bio_scanner.evaluation.texture_audit import MEDAL, RECTANGLES, selected


CROP = (.24, .22, .76, .78)
PHONE_CROP = (.24, .21, .76, .71)
CONDITIONS = {"original": "Original reference", "shadow": "Uneven neutral light",
              "warm": "Dim warm light", "deep_shadow": "Deep shadow with noise", "glare": "Clipped glare"}


def gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"))


def simulate_light(source: np.ndarray, condition: str, seed: int) -> np.ndarray:
    if condition == "original":
        return source
    height, width = source.shape[:2]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    linear = (source.astype(np.float32) / 255) ** 2.2
    if condition == "shadow":
        shade = .10 + .65 * x**2
        linear *= shade
    elif condition == "warm":
        shade = .065 + .24 * (x * y)
        linear *= shade * np.array([1.35, .88, .48], dtype=np.float32)
    elif condition == "deep_shadow":
        linear *= .014 + .037 * (x * y)
    elif condition == "glare":
        linear *= .70
        linear += 1.32 * np.exp(-((x - .6)**2 + (y - .53)**2) / .065)
    else:
        raise ValueError(f"Unknown lighting condition {condition}")
    noise = np.random.default_rng(seed).standard_normal(linear.shape, dtype=np.float32)
    linear += (.001 + .008 * np.sqrt(np.clip(linear, 0, 1))) * noise
    return as_gray(255 * np.clip(linear, 0, 1) ** (1 / 2.2))


def band_signal(patch: np.ndarray) -> np.ndarray:
    gray32 = patch.astype(np.float32)
    detail = cv2.GaussianBlur(gray32, (0, 0), .75) - cv2.GaussianBlur(gray32, (0, 0), 5)
    return detail - detail.mean()


def reference_match(source: np.ndarray, changed: np.ndarray, peak: dict) -> dict:
    first, second = band_signal(source).ravel(), band_signal(changed).ravel()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    correlation = float(np.dot(first, second) / norm) if norm > 1e-8 else 0.
    signal = measure(changed)
    matches = bool(signal["passed"] and correlation >= .6
                   and .8 <= signal["frequency"] / peak["frequency"] <= 1.25
                   and axial_delta(signal["angle"], peak["angle"]) <= np.deg2rad(22))
    return {"correlation": round(correlation, 4), "matches_reference": matches}


def match_summary(rows: list[dict]) -> dict:
    return {
        "matching_windows": sum(row["matches_reference"] for row in rows), "windows": len(rows),
        "median_correlation": round(median(row["correlation"] for row in rows), 3) if rows else None,
    }


def gallery_case(folder, samples, image, key, label, group):
    path = f"images/{key}.png"
    Image.fromarray(image).save(folder / path)
    samples.append({"id": key, "file": path, "label": label, "group": group,
                    "texture_crop": [0, 0, 1, 1]})


def assess_controls(root: Path) -> dict:
    def record(pixels: np.ndarray) -> dict:
        result = assess(pixels, (0, 0), None, None, None, details=False)
        return {key: result[key] for key in ("status", "supported_area_fraction", "faint_windows")}

    y, x = np.indices((130, 164))
    edge = np.where(x + y * .2 < 90, 85, 181).astype(np.uint8)
    controls = [("Flat field", np.full(edge.shape, 118, np.uint8)), ("Single slanted edge", edge)]
    medal = load_image(root / MEDAL)
    controls.extend((label, gray(selected(medal, crop)[0])) for label, crop in RECTANGLES[1:])
    report = {}
    for label, source in controls:
        low_light = simulate_light(np.repeat(source[..., None], 3, axis=2), "warm", 41)[..., 1].copy()
        stages = lighting_stages(low_light)
        report[label] = {"source": record(source), "low_light": record(low_light),
                         "local_contrast": record(stages["local_contrast"]),
                         "lighting_stack": record(stages["lighting_stack"])}
    return report


def audit(data: Path) -> dict:
    folder = data / "lighting"
    (folder / "images").mkdir(parents=True, exist_ok=True)
    gallery = []
    # One capture per subject, with fixed crop and patch locations for every lighting variant.
    references = {}
    for entry in samples_in(data, "fingerprint-reference"):
        if entry["group"] == "Contactless raw frame":
            references.setdefault(entry["subject"], data / "fingerprint-reference" / entry["file"])
    original_subjects = len(references)
    for file in sorted((folder / "sources").glob("*/raw/*_2_1_0.jpg")):
        subject = int(file.name.split("_", 1)[0])
        references.setdefault(subject, file)
    if not references:
        raise ValueError("Controlled contactless reference images are required.")

    cases = []
    processed = {"raw": "Before processing", "exposure": "Exposure and shading", "local_contrast": "Lighting stack",
                 "lighting_stack": "Stack + sharpening"}
    for index, (subject, file) in enumerate(references.items()):
        crop, _ = selected(load_image(file), CROP)
        source = np.asarray(crop.convert("RGB"))
        raw = gray(crop)
        reference = assess(raw, (0, 0), None, None, None, details=False)
        patches = [(item["x"], item["y"], item["size_px"]) for item in reference["patches"]
                   if item["status"] == "supported"]
        windows = [np.s_[y:y + size, x:x + size] for x, y, size in patches]
        peaks = [measure(raw[window]) for window in windows]
        case = {"sample": file.stem, "subject": subject, "conditions": {}}
        for condition, title in CONDITIONS.items():
            simulated = simulate_light(source, condition, 41 + index)
            observed = gray(Image.fromarray(simulated))
            signals = {"raw": observed, **lighting_stages(observed)}
            case["conditions"][condition] = {
                "lighting": lighting_readout(observed),
                "measurements": {name: [reference_match(raw[window], raster[window], peak)
                                       for window, peak in zip(windows, peaks, strict=True)]
                                 for name, raster in signals.items()},
            }
            if index in (0, 1, 2, 3, original_subjects, original_subjects + 1):
                key = f"reference-{index + 1}-{condition}"
                gallery_case(folder, gallery, simulated, key, title, f"Controlled crop {index + 1}")
        cases.append(case)

    phone = {}
    for file in sorted((data / "pad-audit" / "fnf").glob("*.png")):
        image = load_image(file)
        subject = file.stem.split("_")[0]
        is_flash = file.stem.endswith("_flash")
        capture = "Flash" if is_flash else "No flash"
        crop, _ = selected(image, PHONE_CROP)
        observed = gray(crop)
        row = {"lighting": lighting_readout(observed)}
        for name, raster in {"raw": observed, **lighting_stages(observed)}.items():
            result = assess(raster, (0, 0), None, None, None, details=False)
            row[name] = {key: result[key] for key in ("status", "supported_area_fraction", "faint_windows")}
        phone.setdefault(subject, {})[capture] = row
        gallery_case(folder, gallery, np.asarray(crop.convert("RGB")), f"phone-{subject}-{file.stem}", capture,
                     f"Phone pair {subject}")

    write_manifest(folder, "Hu and Zhou controlled captures and public FNF samples", 41, gallery)
    summary = {condition: {name: match_summary(
        [match for case in cases for match in case["conditions"][condition]["measurements"][name]])
        for name in processed} for condition in CONDITIONS}
    return {"subjects": len(cases), "additional_subjects": len(cases) - original_subjects,
            "conditions": CONDITIONS, "processing": processed, "summary": summary,
            "cases": cases, "phone_pairs": phone, "controls": assess_controls(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/lighting-audit.json"))
    args = parser.parse_args()
    result = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
