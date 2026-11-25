"""Audit which regions reach fingertip normalization and check independent tip annotations."""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
from statistics import median

from PIL import Image, ImageFilter

from bio_scanner.benchmark import samples_in
from bio_scanner.detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from bio_scanner.evaluate_hagrid import iou
from bio_scanner.pipeline import analyze_image, load_image


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
TIP_INDICES = (4, 8, 12, 16, 20)
BOX_MATCH_IOU = 0.30


def worker_init(legacy: bool) -> None:
    global detector, refiner
    detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)
    refiner = None
    if not legacy:
        from bio_scanner.hand_pose import HandPoseRefiner, pose_model_path

        refiner = HandPoseRefiner(pose_model_path())


def assign_hands(expected, predicted):
    possible = sorted(((iou(ref["box"], tuple(hand["box"][key] for key in ("x", "y", "width", "height"))), i, j)
                       for i, ref in enumerate(expected) for j, hand in enumerate(predicted)), reverse=True)
    used = set()
    matches = {}
    for overlap, ref_index, prediction in possible:
        if overlap < BOX_MATCH_IOU:
            break
        if ref_index not in used and prediction not in matches:
            matches[prediction] = expected[ref_index]
            used.add(ref_index)
    return matches


def fingertip_counts(sample, hands):
    counts = Counter(images=1, detected_images=int(bool(hands)), detected_hands=len(hands))
    tip_errors = []
    localized_errors = []
    paired_raw_errors = []
    normalized_errors = []
    references = sample.get("keypoints", [])
    matches = assign_hands(references, hands)
    counts["annotated_hands"] = len(references)
    counts["matched_hands"] = len(matches)
    details = []
    for index, hand in enumerate(hands):
        annotation = matches.get(index)
        regions = {region["name"]: region for region in hand["regions"]}
        tips = []
        for name, point_index in zip(FINGERS, TIP_INDICES, strict=True):
            record = regions.get(name, {})
            normalized = "normalization" in record
            counts["generated_crops"] += normalized
            counts["crops_without_pass"] += normalized and record.get("status") != "extracted"
            counts["candidate_pads"] += record.get("status") == "extracted"
            counts["outlined_tips"] += record.get("location") == "outlined"
            if sample.get("view") == "dorsal":
                counts["crops_from_dorsal_images"] += normalized
            if annotation:
                x, y, visibility = annotation["points"][point_index]
                if visibility == 1:
                    counts["annotated_occluded_tips"] += 1
                    counts["crops_for_annotated_occlusions"] += normalized
                if visibility == 2:
                    predicted = hand["landmarks"][point_index]
                    raw_error = hypot(predicted["x"] - x, predicted["y"] - y)
                    tip_errors.append(raw_error)
                    if position := record.get("tip_position"):
                        paired_raw_errors.append(raw_error)
                        localized_errors.append(hypot(position["x"] - x, position["y"] - y))
                    counts["annotated_visible_tips"] += 1
                    counts["crops_for_visible_tips"] += normalized
                    joint_x, joint_y, joint_visible = annotation["points"][point_index - 1]
                    if normalized and joint_visible == 2 and record.get("polygon"):
                        pts = record["polygon"]
                        center = [sum(point[key] for point in pts) / len(pts) for key in ("x", "y")]
                        reference = (joint_x + .59 * (x - joint_x), joint_y + .59 * (y - joint_y))
                        normalized_errors.append(hypot(center[0] - reference[0], center[1] - reference[1]))
            tips.append({
                "finger": name, "status": record.get("status"), "normalized": normalized,
                "reasons": record.get("reasons", []), "width_px": record.get("width_px"),
                "height_px": record.get("height_px"), "distal_length_px": record.get("distal_length_px"),
                "ridge_evidence": record.get("ridge_evidence"),
                "location": record.get("location"), "location_source": record.get("location_source"),
                "tip_position": record.get("tip_position"),
            })
        details.append({"box": hand["box"], "surface": hand["surface"], "tips": tips})
    counts["images_with_crop"] = int(bool(counts["generated_crops"]))
    return {"id": sample["id"], "group": sample.get("view", sample.get("group", "example")),
            "split": sample.get("split", "examples"), "counts": dict(counts),
            "tip_errors_px": tip_errors, "localized_errors_px": localized_errors,
            "paired_raw_errors_px": paired_raw_errors,
            "crop_center_errors_px": normalized_errors, "hands": details}


def evaluate(batch):
    root, dataset, sample = batch
    image = load_image(root / dataset / sample["file"])
    kwargs = {"pose_refiner": refiner} if refiner is not None else {}
    result = fingertip_counts(sample, analyze_image(image, detector, **kwargs)["hands"])
    if dataset == "pad-audit" and result["counts"]["images_with_crop"]:
        transformed = {
            "gaussian_blur_4px": image.filter(ImageFilter.GaussianBlur(4)),
            "quarter_size": image.resize(tuple(max(1, side // 4) for side in image.size), Image.Resampling.LANCZOS),
        }
        result["degradation_checks"] = {
            label: fingertip_counts(sample, analyze_image(frame, detector, **kwargs)["hands"])["counts"]
            for label, frame in transformed.items()
        }
    return result


def summarize(records):
    totals, tip_errors, localized_errors, paired_raw, center_errors = Counter(), [], [], [], []
    for record in records:
        totals.update(record["counts"])
        tip_errors.extend(record["tip_errors_px"])
        localized_errors.extend(record["localized_errors_px"])
        paired_raw.extend(record["paired_raw_errors_px"])
        center_errors.extend(record["crop_center_errors_px"])
    return {
        **totals,
        "median_visible_landmark_error_px": round(median(tip_errors), 2) if tip_errors else None,
        "median_localized_tip_error_px": round(median(localized_errors), 2) if localized_errors else None,
        "median_paired_raw_tip_error_px": round(median(paired_raw), 2) if paired_raw else None,
        "localized_tip_references": len(localized_errors),
        "median_exported_pad_center_error_px": round(median(center_errors), 2) if center_errors else None,
        "exported_pad_center_references": len(center_errors),
    }


def texture_controls(root):
    import numpy as np

    from bio_scanner.fingertips import ridge_evidence

    results = {}
    for file in sorted((root / "pad-audit" / "fnf").glob("*.png")):
        with Image.open(file) as original:
            image = original.convert("L")
        width, height = image.size
        inner = image.crop((round(.24 * width), round(.21 * height), round(.76 * width), round(.71 * height)))
        results[file.name] = {
            "dimensions": inner.size,
            "original": ridge_evidence(np.asarray(inner, dtype=np.float32)),
            "blur_4px": ridge_evidence(np.asarray(inner.filter(ImageFilter.GaussianBlur(4)), dtype=np.float32)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/fingertip-benchmark.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--legacy-controls", action="store_true", help="Run this script with the prior scanner image.")
    args = parser.parse_args()
    public_examples = [
        {"id": "d17d490ed8423eb6", "file": "images/d17d490ed8423eb6.jpg"},
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(args.legacy_controls,)) as pool:
        for dataset in ("open-images", "smoke", "11k-hands", "coco-hand", "pad-audit", "hagrid"):
            samples = public_examples if dataset == "open-images" else samples_in(args.data, dataset)
            if dataset == "hagrid":
                samples = [sample for sample in samples if sample.get("group") == "one"]
            records = list(pool.map(evaluate, ((args.data, dataset, sample) for sample in samples), chunksize=4))
            groups = defaultdict(list)
            for row in records:
                groups[row["group"]].append(row)
            results[dataset] = {"summary": summarize(records),
                                "groups": {group: summarize(rows) for group, rows in groups.items()},
                                "images": records}
            print(dataset, results[dataset]["summary"], flush=True)
    report = {"profile": DEFAULT_PROFILE, "box_match_iou": BOX_MATCH_IOU, "legacy": args.legacy_controls,
              "datasets": results, "texture_controls": {} if args.legacy_controls else texture_controls(args.data)}
    report["closeup_controls"] = {
        row["id"]: row["degradation_checks"] for row in results["pad-audit"]["images"] if "degradation_checks" in row
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
