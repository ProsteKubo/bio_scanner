"""Index the local IITD and OneHand10K releases and audit the scanner on their labels."""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image

from .benchmark import samples_in
from .detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from .enhancement import lighting_readout
from .evaluate_hagrid import iou
from .hand_pose import HandPoseRefiner, pose_model_path
from .pipeline import InvalidImage, image_area, load_image, screen_candidates
from .regions import detail
from .spectral import assess


IITD = "iitd-palmprint"
ONEHAND = "onehand10k"
TIP_INDICES = (4, 8, 12, 16, 20)
SEED = 41


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    temp.replace(path)


def iitd_manifest(folder: Path) -> list[dict]:
    originals, normalized = [], []
    for side in ("Left", "Right"):
        captures = folder / "images" / f"{side} Hand"
        crops = folder / "images" / "Segmented" / side
        frames = {path.stem: path for path in captures.glob("*.JPG")}
        segments = {path.stem: path for path in crops.glob("*.bmp")}
        for stem in sorted(frames.keys() | segments.keys()):
            subject, capture = map(int, stem.split("_"))
            sample_id = f"{side.lower()}-{stem}"
            label = f"{side} · {subject:03d} · Capture {capture}"
            common = {"side": side.lower(), "view": "palmar", "subject": subject, "capture": capture}
            if camera := frames.get(stem):
                entry = {**common, "id": sample_id, "file": str(camera.relative_to(folder)),
                         "label": label, "group": "Native camera frames"}
                if stem in segments:
                    entry["paired_id"] = f"palm-{sample_id}"
                originals.append(entry)
            if crop := segments.get(stem):
                entry = {**common, "id": f"palm-{sample_id}", "file": str(crop.relative_to(folder)),
                         "label": f"{label} · Normalized palm", "group": "Normalized palm crops",
                         "texture_crop": [0, 0, 1, 1]}
                if stem in frames:
                    entry["paired_id"] = sample_id
                normalized.append(entry)
    if not originals or not normalized:
        raise ValueError("Extract the IITD archive under data/iitd-palmprint/images first.")
    return originals + normalized


def onehand_manifest(folder: Path) -> list[dict]:
    samples = []
    for source_split, split in (("test", "holdout"), ("train", "development")):
        partition = folder / "256" / source_split
        images = sorted((partition / "imgs").glob("*.jpg"), key=lambda path: int(path.stem))
        if not images:
            raise ValueError(f"OneHand10K has no images under {partition / 'imgs'}.")
        for photo in images:
            with Image.open(partition / "masks" / f"{photo.stem}.png") as mask:
                binary = mask.convert("L").point(lambda value: 255 if value >= 128 else 0)
                bounds = binary.getbbox()
            points = json.loads((partition / "json" / f"{photo.stem}.json").read_text())
            if len(points) != 21 or binary.size != (256, 256):
                raise ValueError(f"Unexpected OneHand10K annotation format for {photo}.")
            boxes = []
            if bounds:
                x0, y0, x1, y1 = bounds
                boxes = [[x0 / 256, y0 / 256, (x1 - x0) / 256, (y1 - y0) / 256]]
            samples.append({
                "id": f"{source_split}-{photo.stem}", "file": str(photo.relative_to(folder)),
                "label": f"{source_split.title()} · {photo.stem}", "split": split, "boxes": boxes,
                "keypoints": [{"points": [[round(x, 3), round(y, 3), int(0 <= x < 256 and 0 <= y < 256) * 2]
                                          for x, y in points]}],
            })
    return samples


def index_datasets(root: Path) -> None:
    for dataset, title, build in ((IITD, "IIT Delhi Palmprint Image Database V1.0", iitd_manifest),
                                  (ONEHAND, "OneHand10K 256 × 256 copy", onehand_manifest)):
        folder = root / dataset
        samples = build(folder)
        write_json(folder / "manifest.json", {"source": title, "seed": SEED, "samples": samples})
        print(f"{dataset}: indexed {len(samples)} images", flush=True)


def worker_init() -> None:
    global detector, pose
    detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)
    pose = HandPoseRefiner(pose_model_path())
    cv2.setNumThreads(1)


def matched_hand(hands: list[dict], image: Image.Image, expected: list[float]):
    compared = []
    for hand in hands:
        box = hand["box"]
        predicted = (box["x"] / image.width, box["y"] / image.height,
                     box["width"] / image.width, box["height"] / image.height)
        compared.append((iou(expected, predicted), hand))
    overlap, hand = max(compared, key=lambda item: item[0], default=(0., None))
    return round(overlap, 4), hand if overlap >= .5 else None


def score_onehand(image: Image.Image, entry: dict, hands: list[dict]) -> dict:
    overlap, hand = matched_hand(hands, image, entry["boxes"][0]) if entry["boxes"] else (0., None)
    fingertips = entry["keypoints"][0]["points"]
    expected = [i for i in TIP_INDICES if fingertips[i][2]]
    errors, outlined = [], []
    if hand:
        tips = [region for region in hand["regions"] if region["kind"] == "fingertip"]
        for index in expected:
            target = np.array(fingertips[index][:2])
            point = hand["landmarks"][index]
            errors.append(round(float(np.linalg.norm(target - [point["x"], point["y"]])), 3))
            finger = (index - 4) // 4
            if finger < len(tips) and tips[finger]["location"] == "outlined":
                pos = tips[finger]["tip_position"]
                outlined.append(round(float(np.linalg.norm(target - [pos["x"], pos["y"]])), 3))
    return {"mask_available": bool(entry["boxes"]), "box_iou": overlap, "matched": hand is not None,
            "visible_tips": len(expected), "landmark_tip_errors_px": errors, "outlined_tip_errors_px": outlined}


def region_readout(image: Image.Image, region: dict | None) -> dict | None:
    if not region or "source_crop" not in region:
        return None
    box = region["source_crop"]
    x, y, width, height = (box[key] for key in ("x", "y", "width", "height"))
    gray = np.asarray(image.crop((x, y, x + width, y + height)).convert("L"))
    points = np.array([[point["x"], point["y"]] for point in region["polygon"]])
    center = points.mean(axis=0)
    polygon = center + (points - center) / region["crop_scale"]
    quality = assess(gray, (x, y), polygon, None, None, details=False)
    return spectral_record(gray, quality)


def spectral_record(gray: np.ndarray, quality: dict) -> dict:
    sharpness = round(detail(gray.astype(np.float32)), 3) if min(gray.shape) >= 3 else None
    return {"status": quality["status"], "area": quality["supported_area_fraction"],
            "period_px": (quality.get("ridge") or {}).get("period_px"),
            "light": lighting_readout(gray), "sharpness": sharpness}


def score_iitd(image: Image.Image, entry: dict, hands: list[dict], pair_path: Path | None) -> dict:
    hand = max(hands, key=lambda candidate: candidate["palm_span_px"], default=None)
    sample = {
        "hand_detected": hand is not None, "side": entry["side"],
        "side_correct": bool(hand and (hand["handedness"] or "").lower() == entry["side"]),
        "palmar": bool(hand and hand["surface"]["view"] == "palmar"),
        "palm_ready": bool(hand and hand["usable_for_roi"] and hand["surface"]["view"] == "palmar"),
        "outlines": 0, "large_outlines": 0, "fingerprint_pngs": [],
    }
    palm, tips = None, []
    if hand:
        palm = next((region for region in hand["regions"] if region["name"] == "Palm"), None)
        tips = [region for region in hand["regions"]
                if region["kind"] == "fingertip" and region["location"] == "outlined"]
        sample.update(outlines=len(tips), fingerprint_pngs=hand["fingerprint_inputs"],
                      large_outlines=sum("small_fingertip" not in tip["reasons"] for tip in tips))
    if pair_path:
        normalized = None
        try:
            crop = np.asarray(load_image(pair_path).convert("L"))
        except InvalidImage as exc:
            sample["normalized_decode_error"] = str(exc.__cause__ or exc)
        else:
            quality = assess(crop, (0, 0), None, None, None, details=False)
            normalized = spectral_record(crop, quality)
        sample["texture"] = {
            "native_palm": region_readout(image, palm), "normalized_palm": normalized,
            "fingertips": {tip["name"]: region_readout(image, tip) for tip in tips},
        }
    return sample


def evaluate_batch(batch):
    rows = []
    for dataset, path, entry, pair_path in batch:
        try:
            image = load_image(path)
        except InvalidImage as exc:
            rows.append((dataset, entry["id"], {"decode_error": str(exc.__cause__ or exc)}))
            continue
        hands = screen_candidates(detector.detect(image), image, image_area(image, None), False, False, pose)
        sample = score_iitd(image, entry, hands, pair_path) if dataset == IITD else score_onehand(image, entry, hands)
        rows.append((dataset, entry["id"], {"size": image.size, "detections": len(hands), **sample}))
    return rows


def spectral_summary(samples: list[dict]) -> dict:
    statuses = Counter(sample["status"] for sample in samples)
    sizes = [sample["period_px"] for sample in samples if sample["period_px"] is not None]
    sharpness = [sample["sharpness"] for sample in samples if sample["sharpness"] is not None]
    return {"regions": len(samples), "statuses": dict(statuses),
            "with_supported_area": sum(sample["area"] > 0 for sample in samples),
            "median_supported_area": round(median(sample["area"] for sample in samples), 4) if samples else None,
            "median_luminance": round(median(sample["light"]["median_luminance"] for sample in samples), 2) if samples else None,
            "median_sharpness": round(median(sharpness), 3) if sharpness else None,
            "median_period_px": round(median(sizes), 2) if sizes else None}


def summarize(data: dict) -> dict:
    iitd = [sample for sample in data[IITD].values() if "decode_error" not in sample]
    onehand = [sample for sample in data[ONEHAND].values() if "decode_error" not in sample]
    iitd_errors = len(data[IITD]) - len(iitd)
    onehand_errors = len(data[ONEHAND]) - len(onehand)
    paired = [sample["texture"] for sample in iitd if "texture" in sample]
    hand_fields = ("hand_detected", "side_correct", "palmar", "palm_ready", "outlines", "large_outlines")
    hand_counts = {field: sum(sample[field] for sample in iitd) for field in hand_fields}
    tip_errors = [error for sample in onehand for error in sample["landmark_tip_errors_px"]]
    outline_errors = [error for sample in onehand for error in sample["outlined_tip_errors_px"]]
    return {
        IITD: {"images": len(iitd), "decode_errors": iitd_errors, "sizes": size_histogram(iitd), **hand_counts,
               "images_with_fingerprint_pngs": sum(bool(sample["fingerprint_pngs"]) for sample in iitd),
               "fingerprint_pngs": sum(len(sample["fingerprint_pngs"]) for sample in iitd),
               "paired_images": len(paired),
               "native_palm": spectral_summary([sample["native_palm"] for sample in paired if sample["native_palm"]]),
               "normalized_palm": spectral_summary([sample["normalized_palm"] for sample in paired if sample["normalized_palm"]]),
               "fingertips": spectral_summary([tip for sample in paired for tip in sample["fingertips"].values() if tip])},
        ONEHAND: {"images": len(onehand), "decode_errors": onehand_errors, "sizes": size_histogram(onehand),
                  "mask_boxes": sum(sample["mask_available"] for sample in onehand),
                  "matched": sum(sample["matched"] for sample in onehand),
                  "visible_tips": sum(sample["visible_tips"] for sample in onehand),
                  "landmark_tips_compared": len(tip_errors), "outline_tips_compared": len(outline_errors),
                  "landmarks_within_12px": sum(error <= 12 for error in tip_errors),
                  "outlines_within_12px": sum(error <= 12 for error in outline_errors),
                  "median_landmark_error_px": round(median(tip_errors), 2) if tip_errors else None,
                  "median_outline_error_px": round(median(outline_errors), 2) if outline_errors else None},
    }


def size_histogram(records: list[dict]) -> dict:
    return dict(Counter(f"{size[0]} × {size[1]}" for size in (sample["size"] for sample in records)))


def audit(root: Path, workers: int, output: Path) -> None:
    iitd = samples_in(root, IITD)
    all_onehand = samples_in(root, ONEHAND)
    onehand = [entry for entry in all_onehand if entry["split"] == "holdout"]
    if not iitd or not onehand:
        raise ValueError("Index both releases before auditing.")
    indexes = {entry["id"]: entry for entry in iitd}
    originals = [entry for entry in iitd if entry["group"] == "Native camera frames"]
    # Select one capture per subject and side before scoring the detector or texture.
    rng = random.Random(SEED)
    shuffled = originals.copy()
    rng.shuffle(shuffled)
    selected = {}
    for entry in shuffled:
        if "paired_id" in entry:
            selected.setdefault((entry["subject"], entry["side"]), entry["id"])
    paired_ids = set(selected.values())
    paths = [(IITD, root / IITD / entry["file"], entry,
              root / IITD / indexes[entry["paired_id"]]["file"] if entry["id"] in paired_ids else None)
             for entry in originals]
    paths.extend((ONEHAND, root / ONEHAND / entry["file"], entry, None) for entry in onehand)
    batches = [paths[index:index + 24] for index in range(0, len(paths), 24)]
    data = {IITD: {}, ONEHAND: {}}
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        for index, results in enumerate(pool.map(evaluate_batch, batches), 1):
            for dataset, sample_id, result in results:
                data[dataset][sample_id] = result
            if index % 10 == 0 or index == len(batches):
                print(f"{sum(map(len, data.values()))}/{len(paths)} images scored", flush=True)
    summary = summarize(data)
    summary[IITD]["subjects"] = len({entry["subject"] for entry in originals})
    summary[IITD]["normalized_crops_in_archive"] = len(iitd) - len(originals)
    summary[ONEHAND]["archive_images"] = len(all_onehand)
    write_json(output, {"profile": DEFAULT_PROFILE, "seed": SEED, "summary": summary, "images": data})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("index", "audit"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/local-hand-datasets.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "index":
        index_datasets(args.data)
    else:
        audit(args.data, args.workers, args.output)


if __name__ == "__main__":
    main()
