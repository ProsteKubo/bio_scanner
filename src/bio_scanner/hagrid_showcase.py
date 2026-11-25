"""Screen every imported HaGRID original and shortlist useful fingertip examples."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .hagrid_native_audit import init_worker
from . import hagrid_native_audit as scanner
from .nfiq2 import score_photo
from .pipeline import analyze_image, image_area, load_image
from .spectral import SIZES, assess, measure


FINGERS = {4: "Thumb", 8: "Index", 12: "Middle", 16: "Ring", 20: "Little"}
GESTURE_FINGERS = {
    "one": (8,), "peace": (8, 12), "two_up": (8, 12),
    "like": (4,), "little_finger": (20,), "thumb_index": (4, 8),
    "four": (8, 12, 16, 20), "palm": tuple(FINGERS),
}


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    temporary.replace(path)


def jobs(root: Path, samples: list[dict]):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["publisher_split"], sample["group"]].append(sample)
    with ZipFile(root / "source" / "annotations.zip") as annotations:
        for (split, gesture), rows in groups.items():
            entries = json.loads(annotations.read(f"annotations/{split}/{gesture}.json"))
            for sample in rows:
                landmarks = entries.get(sample["id"], {}).get("hand_landmarks") or []
                index = sample["primary_box"]
                hand = landmarks[index] if index < len(landmarks) else None
                yield root, sample, hand


def window_specs(sample: dict, hand, size: tuple[int, int]) -> list[tuple]:
    width, height = size
    windows = []
    if hand and len(hand) == 21:
        for index in GESTURE_FINGERS.get(sample["group"], FINGERS):
            tip_x, tip_y = hand[index][:2]
            joint_x, joint_y = hand[index - 1][:2]
            dx, dy = (joint_x - tip_x) * width, (joint_y - tip_y) * height
            length = hypot(dx, dy)
            eligible = [side for side in SIZES[:4] if side <= 1.05 * length]
            if not eligible:
                continue
            for side in eligible[-2:]:
                for position in (.38, .69):
                    windows.append((round(tip_x * width + position * dx), round(tip_y * height + position * dy),
                                    side, FINGERS[index]))
    if windows:
        return windows
    x, y, w, h = sample["boxes"][sample["primary_box"]]
    return [(round((x + u * w) * width), round((y + v * h) * height), 24, None)
            for u in (.25, .5, .75) for v in (.18, .35)]


def screen(job) -> dict:
    root, sample, hand = job
    # OpenCV decodes directly to native grayscale and applies EXIF orientation.
    pixels = cv2.imread(str(root / sample["file"]), cv2.IMREAD_GRAYSCALE)
    result = {"sample": sample["id"], "gesture": sample["group"], "split": sample["split"]}
    if pixels is None:
        return {**result, "status": "decode_error"}
    height, width = pixels.shape
    best = strongest = None
    for x, y, side, finger in window_specs(sample, hand, (width, height)):
        left, top = x - side // 2, y - side // 2
        if left < 0 or top < 0 or left + side > width or top + side > height:
            continue
        reading = measure(pixels[top:top + side, left:left + side])
        if not (reading["passed"] or reading["faint"]):
            continue
        rank = (bool(reading["stable_center"]), bool(reading["passed"]),
                float(reading["contrast"] * reading["concentration"] * reading["fit"]))
        if strongest is None or rank > strongest:
            strongest = rank
            radius = max(38, round(1.35 * side))
            area = [max(0, x - radius), max(0, y - radius), min(width, x + radius), min(height, y + radius)]
            best = {"finger": finger, "box": area, "period_px": round(1 / reading["frequency"], 2),
                    "center_supported": rank[0], "passed": rank[1],
                    "strength": round(rank[-1], 4)}
    return {**result, "status": "candidate" if best else "no_repeat", "window": best}


def shortlist(screened: list[dict], per_gesture: int, audit_path: Path) -> dict:
    groups = defaultdict(list)
    for row in screened:
        if row.get("window"):
            groups[row["gesture"], row["split"]].append(row)
    selected = {}
    for group in groups.values():
        group.sort(key=lambda row: (row["window"]["center_supported"], row["window"]["passed"],
                                   row["window"]["strength"], row["sample"]), reverse=True)
        selected.update((row["sample"], row["window"]) for row in group[:per_gesture])
    if audit_path.is_file():
        for row in json.loads(audit_path.read_text())["cases"]:
            if row["images_with_nfiq_score"] or row["images_with_fingerprint_export"]:
                selected.setdefault(row["sample"], None)
    return selected


def best_score(readings) -> int | None:
    return max((row["score"] for reading in readings for row in (reading, reading.get("lighting_corrected", {}))
                if row.get("status") == "scored"), default=None)


def verify(job) -> dict:
    root, sample, window = job
    image = load_image(root / sample["file"])
    automatic = analyze_image(image, scanner.detector, previews=True, pose_refiner=scanner.pose, score_quality=True)
    hands = automatic["hands"]
    regions = [region for hand in hands for region in hand["regions"]] + automatic["partial_fingertips"]
    scores = [(score, region["name"]) for region in regions if "nfiq2" in region
              and (score := best_score((region["nfiq2"],))) is not None]
    top_score, region_name = max(scores, default=(None, None))
    result = {"sample": sample["id"], "gesture": sample["group"], "split": sample["split"],
              "subject": sample["subject"], "auto_nfiq": top_score, "auto_region": region_name,
              "fingerprint_export": any(hand["fingerprint_inputs"] for hand in hands)}
    if window:
        left, top, right, bottom = window["box"]
        rect = (left / image.width, top / image.height, right / image.width, bottom / image.height)
        area = image_area(image, rect)
        gray = image.crop(area.bounds()).convert("L")
        reading = assess(np.asarray(gray), (area.x, area.y), None, None, None, details=False)
        support = reading["supported_area_fraction"]
        if support > 0:
            result.update(texture_crop=rect, ridge_support=support, ridge_spacing_px=reading["supported_spacing_px"]["median"],
                          guided_nfiq=best_score((score_photo(gray, reading),)), guided_finger=window["finger"])
    return result


def choose(examples: list[dict], limit: int) -> list[dict]:
    valid = [row for row in examples if row["auto_nfiq"] is not None or row.get("ridge_support", 0) >= .12
             or row["fingerprint_export"]]
    valid.sort(key=lambda row: (
        row["auto_nfiq"] is not None, row.get("guided_nfiq") is not None,
        row["auto_nfiq"] if row["auto_nfiq"] is not None else -1, row.get("ridge_support", 0),
        row["split"] == "holdout", row["sample"],
    ), reverse=True)
    counts = Counter()
    subjects = set()
    selected = []
    for row in valid:
        if row["subject"] in subjects or counts[row["gesture"]] >= 3:
            continue
        subjects.add(row["subject"])
        counts[row["gesture"]] += 1
        selected.append(row)
        if len(selected) >= limit:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hagrid-v2"))
    parser.add_argument("--output", type=Path, default=Path("results/hagrid-v2-showcase.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-gesture", type=int, default=20, help="Review this many candidates per gesture and split.")
    parser.add_argument("--limit", type=int, default=18, help="Maximum number of distinct-subject showcase photos.")
    args = parser.parse_args()
    if min(args.workers, args.per_gesture, args.limit) < 1:
        parser.error("Worker and sample counts must be positive.")
    data = (args.data / "manifest.json").read_bytes()
    samples = json.loads(data)["samples"]
    manifest_digest = sha256(data).hexdigest()
    screen_path = args.output.with_name(args.output.stem + "-screen.json")
    cache = json.loads(screen_path.read_text()) if screen_path.is_file() else {}
    screened = cache.get("rows") if cache.get("manifest_sha256") == manifest_digest else None
    if screened is None:
        screened = []
        cv2.setNumThreads(1)
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for index, row in enumerate(workers.map(screen, jobs(args.data, samples), chunksize=32), 1):
                screened.append(row)
                if index % 1000 == 0 or index == len(samples):
                    print(f"Screened {index}/{len(samples)} originals", flush=True)
        write_report(screen_path, {"manifest_sha256": manifest_digest, "rows": screened})
    candidates = shortlist(screened, args.per_gesture, args.output.with_name("hagrid-v2-audit.json"))
    to_review = [(args.data, sample, candidates[sample["id"]]) for sample in samples if sample["id"] in candidates]
    print(f"Reviewing {len(to_review)} candidates in the scanner", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as workers:
        reviewed = list(workers.map(verify, to_review))
    selected = choose(reviewed, args.limit)
    report = {"manifest_sha256": manifest_digest, "screened": len(screened),
              "screen_outcomes": dict(Counter(row["status"] for row in screened)),
              "reviewed": len(reviewed), "selected": selected, "candidates": reviewed}
    write_report(args.output, report)
    print(f"Selected {len(selected)} examples across {len({row['gesture'] for row in selected})} gestures", flush=True)


if __name__ == "__main__":
    main()
