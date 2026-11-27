"""Check the native HaGRID import on held-out representative and large-hand photos."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from statistics import median

import cv2

from bio_scanner.evaluation.benchmark import samples_in
from bio_scanner.core.detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from bio_scanner.evaluation.evaluate_hagrid import compare_boxes
from bio_scanner.core.hand_pose import HandPoseRefiner, pose_model_path
from bio_scanner.quality.nfiq2 import best_score
from bio_scanner.core.pipeline import analyze_image, load_image


def init_worker() -> None:
    global detector, pose
    cv2.setNumThreads(1)
    detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)
    pose = HandPoseRefiner(pose_model_path())


def review(job: tuple[Path, dict]) -> dict:
    root, sample = job
    image = load_image(root / "hagrid-v2" / sample["file"])
    reading = analyze_image(image, detector, score_quality=True, pose_refiner=pose)
    hands = reading["hands"]
    predictions = [[box["x"] / image.width, box["y"] / image.height, box["width"] / image.width,
                    box["height"] / image.height] for box in (hand["box"] for hand in hands)]
    missed, extra = compare_boxes(sample["boxes"], predictions)
    regions = [region for hand in hands for region in hand["regions"]] + reading["partial_fingertips"]
    quality = [region["nfiq2"] for region in regions if "nfiq2" in region]
    return {
        "sample": sample["id"], "gesture": sample["group"], "selection": sample["selection"],
        "hand_box_short_side_px": sample["hand_box_short_side_px"],
        "matched": len(sample["boxes"]) - len(missed), "missed": len(missed), "unmatched": len(extra),
        "images_with_fingerprint_export": int(any(hand["fingerprint_inputs"] for hand in hands)),
        "images_with_ridge_spacing": int(any("ridge_spacing_px" in row for row in quality)),
        "images_with_nfiq_score": int(best_score(quality) is not None),
    }


def summarize(rows: list[dict]) -> dict:
    keys = ("matched", "missed", "unmatched", "images_with_fingerprint_export",
            "images_with_ridge_spacing", "images_with_nfiq_score")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    return {"images": len(rows), "median_hand_box_short_side_px": median(row["hand_box_short_side_px"] for row in rows),
            **totals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/hagrid-v2-audit.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-gesture", type=int, default=16, help="Photos per gesture and selection group.")
    args = parser.parse_args()
    samples = samples_in(args.data, "hagrid-v2")
    if min(args.workers, args.per_gesture) < 1 or not samples:
        parser.error("Import HaGRID v2 first and use positive counts.")
    eligible = defaultdict(list)
    for sample in samples:
        if sample["split"] == "holdout":
            eligible[sample["group"], sample["selection"]].append(sample)
    selected = []
    for (gesture, selection), group in eligible.items():
        size = min(args.per_gesture, len(group))
        if selection == "representative":
            selected.extend(random.Random(f"41:{gesture}").sample(group, size))
        else:
            selected.extend(group[:size])
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as workers:
        rows = list(workers.map(review, ((args.data, sample) for sample in selected)))
    by_selection = {group: summarize([row for row in rows if row["selection"] == group])
                    for group in ("large hand", "representative")}
    counts = Counter(sample["group"] for sample in samples)
    result = {"images": len(samples), "gestures": counts, "profile": DEFAULT_PROFILE,
              "native_bytes": sum(sample["bytes"] for sample in samples), "cohorts": by_selection, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(args.output)
    print(json.dumps(by_selection, indent=2))


if __name__ == "__main__":
    main()
