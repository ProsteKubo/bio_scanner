"""Check repeatability under controlled rotation and measure retries on missed scenes."""
import argparse
import base64
import json
import random
from io import BytesIO
from math import cos, hypot, radians, sin
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from bio_scanner.evaluation.benchmark import ratio, samples_in
from bio_scanner.core.detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from bio_scanner.evaluation.evaluate_hagrid import compare_boxes, iou
from bio_scanner.core.pipeline import analyze_image, load_image


ANGLES = (15, 45, 90, -90, 180)


def primary_hand(result: dict) -> dict | None:
    return max(result["hands"], key=lambda hand: hand["palm_span_px"], default=None)


def normalized_pixels(region: dict) -> np.ndarray:
    payload = region["normalization"]["preview"].split(",", 1)[1]
    with Image.open(BytesIO(base64.b64decode(payload))) as raster:
        return np.asarray(raster, dtype=np.float32)


def compare_palms(reference: dict, candidate: dict, angle: int, before: tuple[int, int],
                  after: tuple[int, int]) -> dict:
    first, second = reference["regions"][0], candidate["regions"][0]
    base_rotation = first["alignment"]["rotation_deg_ccw"]
    new_rotation = second["alignment"]["rotation_deg_ccw"]
    angular_error = abs((new_rotation - base_rotation + angle + 180) % 360 - 180)
    base = np.mean([(point["x"], point["y"]) for point in first["polygon"]], axis=0)
    new = np.mean([(point["x"], point["y"]) for point in second["polygon"]], axis=0)
    x, y = new - np.array(after) / 2
    theta = radians(angle)
    unrotated = np.array([x * cos(theta) - y * sin(theta), x * sin(theta) + y * cos(theta)]) + np.array(before) / 2
    crop_a, crop_b = normalized_pixels(first), normalized_pixels(second)
    together = (crop_a[..., 1] > 0) & (crop_b[..., 1] > 0)
    pixel_error = float(np.abs(crop_a[..., 0] - crop_b[..., 0])[together].mean()) if together.any() else None
    return {
        "angle_error_deg": round(angular_error, 2),
        "center_shift_palm_spans": round(hypot(*(base - unrotated)) / reference["palm_span_px"], 4),
        "mean_abs_gray_difference": round(pixel_error, 2) if pixel_error is not None else None,
        "same_surface": reference["surface"]["view"] == candidate["surface"]["view"],
        "same_handedness": reference["handedness"] == candidate["handedness"],
    }


def controlled_rotations(root: Path, detector: MediaPipeDetector, seed: int) -> dict:
    variants = [sample for sample in samples_in(root, "variants") if sample["group"] == "original"]
    if not variants:
        raise ValueError("Run the 11k Hands degradation benchmark before the alignment benchmark.")
    rng = random.Random(seed)
    subjects = []
    for view in ("palmar", "dorsal"):
        group = [item for item in variants if item["view"] == view]
        subjects.extend(rng.sample(group, min(15, len(group))))
    outcomes = {str(angle): [] for angle in ANGLES}
    base_ready = 0
    base_detected = 0
    for sample in subjects:
        image = load_image(root / "11k-hands" / f"images/{sample['original_id']}.jpg")
        reference = primary_hand(analyze_image(image, detector, previews=True, normalize_hand_surface=True))
        reference_available = bool(reference and reference["regions"] and "normalization" in reference["regions"][0])
        base_detected += reference is not None
        base_ready += bool(reference and reference["usable_for_roi"])
        for angle in ANGLES:
            changed = image.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR)
            hand = primary_hand(analyze_image(changed, detector, previews=True, normalize_hand_surface=True))
            row = {
                "id": sample["original_id"], "view": sample["view"], "reference_detected": reference is not None,
                "detected": hand is not None, "ready": bool(hand and hand["usable_for_roi"]),
            }
            if reference_available and hand and hand["regions"] and "normalization" in hand["regions"][0]:
                row.update(compare_palms(reference, hand, angle, image.size, changed.size))
            outcomes[str(angle)].append(row)

    def summarize(rows: list[dict]) -> dict:
        errors = {}
        for key in ("angle_error_deg", "center_shift_palm_spans", "mean_abs_gray_difference"):
            values = [row[key] for row in rows if row.get(key) is not None]
            errors[key] = round(median(values), 3) if values else None
        paired = [row for row in rows if "same_surface" in row]
        return {
            "images": len(rows), "detected": sum(row["detected"] for row in rows),
            "ready": sum(row["ready"] for row in rows), "comparable_pairs": len(paired), **errors,
            "same_surface": sum(row["same_surface"] for row in paired),
            "same_handedness": sum(row["same_handedness"] for row in paired),
        }
    return {
        "originals": len(subjects), "original_detected": base_detected, "original_ready": base_ready,
        "angles": {angle: {"summary": summarize(rows), "images": rows} for angle, rows in outcomes.items()},
    }


def boxes_from(result: dict) -> list[list[float]]:
    width, height = result["image"]["width"], result["image"]["height"]
    return [
        [box["x"] / width, box["y"] / height, box["width"] / width, box["height"] / height]
        for box in (hand["box"] for hand in result["hands"])
    ]


def focus_on(box: list[float]) -> tuple[float, float, float, float]:
    x, y, width, height = box
    pad = 0.45 * max(width, height)
    return max(0, x - pad), max(0, y - pad), min(1, x + width + pad), min(1, y + height + pad)


def retry_misses(root: Path, dataset: str, previous: dict, detector: MediaPipeDetector) -> dict:
    samples = samples_in(root, dataset)
    report = previous["datasets"][dataset][DEFAULT_PROFILE]["holdout"]["images"]
    misses = [sample for sample in samples if sample["id"] in report
              and not report[sample["id"]]["counts"]["images_with_detection"]]
    records = []
    for sample in misses:
        image = load_image(root / dataset / sample["file"])
        start = perf_counter()
        rotated = analyze_image(image, detector, rotation_retry=detector.detect_view)
        rotated_boxes = boxes_from(rotated)
        elapsed = 1000 * (perf_counter() - start)
        if not rotated["rotation_attempts"]:
            raise ValueError(f"Previous benchmark and current whole-image run disagree on {sample['id']}.")
        localized = []
        for expected in sample["boxes"]:
            crop = focus_on(expected)
            if min((crop[2] - crop[0]) * image.width, (crop[3] - crop[1]) * image.height) < 8:
                continue
            focused = analyze_image(image, detector, crop)
            for box in boxes_from(focused):
                if all(iou(box, existing) < 0.5 for existing in localized):
                    localized.append(box)
        expected = sample["boxes"]
        missing, extra = compare_boxes(expected, rotated_boxes)
        assisted_missing, assisted_extra = compare_boxes(expected, localized)
        records.append({
            "id": sample["id"], "labeled_hands": len(expected),
            "rotation_matches": len(expected) - len(missing), "rotation_unmatched": len(extra),
            "annotation_assisted_matches": len(expected) - len(assisted_missing),
            "annotation_assisted_unmatched": len(assisted_extra),
            "rotation_boxes": rotated_boxes, "annotation_assisted_boxes": localized,
            "rotation_passes": rotated["rotation_attempts"], "milliseconds": round(elapsed, 1),
        })
    totals = {key: sum(row[key] for row in records)
              for key in ("labeled_hands", "rotation_matches", "rotation_unmatched",
                          "annotation_assisted_matches", "annotation_assisted_unmatched")}
    baseline = previous["datasets"][dataset][DEFAULT_PROFILE]["holdout"]["summary"]
    recall = ratio(baseline["matched"] + totals["rotation_matches"], baseline["matched"] + baseline["missed"])
    precision = ratio(baseline["matched"] + totals["rotation_matches"],
                      baseline["matched"] + baseline["unmatched"] + totals["rotation_matches"] + totals["rotation_unmatched"])
    return {"summary": {
        "images": len(records), **totals, "recall_with_rotation": recall, "precision_with_rotation": precision,
        "no_hand_controls": sum(not row["labeled_hands"] for row in records),
        "false_detections_on_controls": sum(bool(row["rotation_boxes"]) and not row["labeled_hands"] for row in records),
    }, "images": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("results/alignment-benchmark.json"))
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)
    try:
        studies = {}
        for dataset in ("open-images", "hagrid"):
            studies[dataset] = retry_misses(args.data, dataset, baseline, detector)
            print(dataset, studies[dataset]["summary"], flush=True)
        rotations = controlled_rotations(args.data, detector, args.seed)
        for angle, entry in rotations["angles"].items():
            print(angle, entry["summary"], flush=True)
    finally:
        detector.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps({"profile": DEFAULT_PROFILE, "seed": args.seed, "rotation_retry": studies,
                               "controlled_rotations": rotations}, indent=2) + "\n")
    temp.replace(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
