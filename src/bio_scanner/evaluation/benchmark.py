"""Run the local hand benchmark and save per-image results for the web inspector."""
import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageFilter

from bio_scanner.core.detection import DEFAULT_PROFILE, PROFILES, MediaPipeDetector, model_path
from bio_scanner.datasets.download_benchmarks import write_manifest
from bio_scanner.evaluation.evaluate_hagrid import compare_boxes
from bio_scanner.core.pipeline import analyze_image, load_image


DATASETS = {
    "open-images": "Open Images",
    "hagrid": "HaGRID v1",
    "11k-hands": "11k Hands original sample",
    "variants": "11k Hands degradation",
    "smoke": "Example photos",
}
EXTRA_DATASETS = {
    "open-images-native": "Open Images higher resolution",
    "hagrid-native": "HaGRID native resolution",
    "hagrid-v2": "HaGRID v2 originals",
    "freihand": "FreiHAND v2 evaluation",
}
SMOKE = (
    ("hands-01-612x612.jpg", "Provided gesture photo"),
    ("left-hand.jpg", "Close-up palm"),
    ("open-hand.jpg", "Hand with drawn landmarks"),
    ("test2.jpg", "Crowded group photo"),
)
VARIANTS = {
    "scale": (0.50, 0.25, 0.125, 0.0625),
    "blur": (0.5, 1, 2, 4),
    "jpeg": (90, 70, 45, 20),
    "smoothing": (1, 2, 4, 8),
    "sharpening": (50, 100, 150, 200),
}


def samples_in(root: Path, dataset: str) -> list[dict]:
    if dataset == "smoke":
        return [
            {"id": Path(file).stem, "file": file, "label": label}
            for file, label in SMOKE if (root / dataset / file).is_file()
        ]
    manifest = root / dataset / "manifest.json"
    return json.loads(manifest.read_text())["samples"] if manifest.is_file() else []


def degrade(image: Image.Image, effect: str, value: float) -> Image.Image:
    if effect == "scale":
        thumbnail = image.resize(
            tuple(max(1, round(size * value)) for size in image.size), Image.Resampling.LANCZOS
        )
        background = image.resize((1, 1), box=(0, 0, image.width, 1)).getpixel((0, 0))
        frame = Image.new("RGB", image.size, background)
        frame.paste(thumbnail, ((image.width - thumbnail.width) // 2, (image.height - thumbnail.height) // 2))
        return frame
    if effect == "blur":
        return image.filter(ImageFilter.GaussianBlur(value))
    if effect == "smoothing":
        return image.filter(ImageFilter.BoxBlur(value))
    if effect == "sharpening":
        return image.filter(ImageFilter.UnsharpMask(radius=2, percent=int(value), threshold=3))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=int(value))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def make_variants(root: Path, seed: int, subjects_per_view: int) -> None:
    directory = root / "variants"
    (directory / "images").mkdir(parents=True, exist_ok=True)
    originals = defaultdict(list)
    full_manifest = root / "11k-hands" / "full-manifest.json"
    source = json.loads(full_manifest.read_text())["samples"] if full_manifest.is_file() else samples_in(root, "11k-hands")
    for sample in source:
        if sample["split"] == "holdout":
            originals[sample["view"]].append(sample)
    subject_counts = [{sample["subject"] for sample in originals[view]} for view in ("palmar", "dorsal")]
    subjects_per_view = min(subjects_per_view, *(len(group) for group in subject_counts),
                            len(set.union(*subject_counts)) // 2)
    if subjects_per_view < 1:
        raise ValueError("Controlled degradation needs held-out subjects with palmar and dorsal images.")
    rng = random.Random(seed)
    samples = []
    subjects = set()
    for view in ("palmar", "dorsal"):
        group = sorted(originals[view], key=lambda sample: sample["id"])
        rng.shuffle(group)
        selected = []
        for original in group:
            if original["subject"] not in subjects:
                subjects.add(original["subject"])
                selected.append(original)
            if len(selected) == subjects_per_view:
                break
        for original in selected:
            image = load_image(root / "11k-hands" / original["file"])
            for effect, levels in (("original", (0,)), *VARIANTS.items()):
                for level in levels:
                    image_id = f"{original['id']}-{effect}-{level}"
                    file = f"images/{image_id}.png"
                    (image if effect == "original" else degrade(image, effect, level)).save(directory / file)
                    samples.append({
                        **original, "id": image_id, "file": file, "original_id": original["id"],
                        "group": effect, "level": level,
                    })
    write_manifest(directory, "11k Hands controlled degradation", seed, samples)


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def measure(data: list[dict]) -> dict:
    totals = Counter()
    for record in data:
        totals.update(record["counts"])
    total = len(data)
    tp, fp, fn = [totals[key] for key in ("matched", "unmatched", "missed")]
    return {
        "images": total, **totals, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "detection_rate": ratio(totals["images_with_detection"], total),
        "region_ready_rate": ratio(totals["images_with_ready_region"], total),
        "side_accuracy": ratio(totals["side_correct"], totals["side_labeled"]),
        "surface_accuracy": ratio(totals["surface_correct"], totals["surface_labeled"]),
        "median_latency_ms": round(sorted(row["milliseconds"] for row in data)[total // 2], 1),
    }


def evaluate_records(root: Path, dataset: str, samples: list[dict], detector: MediaPipeDetector) -> list[dict]:
    records = []
    for sample in samples:
        image = load_image(root / dataset / sample["file"])
        start = perf_counter()
        result = analyze_image(image, detector)
        elapsed = 1000 * (perf_counter() - start)
        hands = result["hands"]
        boxes = [
            [box["x"] / image.width, box["y"] / image.height, box["width"] / image.width, box["height"] / image.height]
            for box in (hand["box"] for hand in hands)
        ]
        counts = {
            "images_with_detection": int(bool(hands)),
            "images_with_ready_region": int(any(hand["usable_for_roi"] for hand in hands)),
            "detections": len(hands),
            "hands_ready": sum(hand["usable_for_roi"] for hand in hands),
            "finger_candidates": sum(
                region["status"] == "extracted" for hand in hands for region in hand["regions"][1:]
            ),
        }
        record = {"id": sample["id"], "counts": counts, "boxes": boxes, "milliseconds": round(elapsed, 2)}
        if "boxes" in sample:
            missed, extra = compare_boxes(sample["boxes"], boxes)
            counts.update(matched=len(sample["boxes"]) - len(missed), unmatched=len(extra), missed=len(missed))
            record.update(missed_indices=sorted(missed), unmatched_indices=sorted(extra))
        if "view" in sample:
            hand = max(hands, key=lambda item: item["palm_span_px"], default=None)
            surface = hand["surface"]["view"] if hand else None
            side = hand["handedness"] if hand else None
            counts.update(
                side_labeled=1, side_correct=int(bool(side and side.lower() == sample["side"])),
                surface_labeled=1, surface_correct=int(surface == sample["view"]),
                surface_unknown=int(surface in (None, "unknown")),
            )
            record.update(side=side, surface=surface, palm_span_px=hand["palm_span_px"] if hand else None,
                          palm_sharpness=hand["palm_sharpness"] if hand else None)
        records.append(record)
    return records


def summarize_samples(samples: list[dict], records: list[dict]) -> dict:
    by_group = defaultdict(list)
    for sample, record in zip(samples, records, strict=True):
        if "group" in sample:
            label = sample["group"]
            if label != "original" and "level" in sample:
                label += f" {sample['level']}"
            by_group[label].append(record)
    return {
        "summary": measure(records),
        "groups": {group: measure(rows) for group, rows in by_group.items()},
        "images": {record["id"]: record for record in records},
    }


def evaluate_samples(root: Path, dataset: str, samples: list[dict], detector: MediaPipeDetector) -> dict:
    return summarize_samples(samples, evaluate_records(root, dataset, samples, detector))


def worker_init(profile: str) -> None:
    global worker_detector
    worker_detector = MediaPipeDetector.for_profile(model_path(), profile)


def worker_batch(batch: tuple[Path, str, list[dict]]) -> list[dict]:
    root, dataset, samples = batch
    return evaluate_records(root, dataset, samples, worker_detector)


def screening_audit(report: dict) -> dict:
    datasets = report["datasets"]
    conditions = (
        ("Clean 11k originals", "expected_ready", datasets.get("variants", {}).get(DEFAULT_PROFILE, {})
         .get("holdout", {}).get("groups", {}).get("original")),
        ("Paired 11k images with strong Gaussian blur (4 px)", "expected_review",
         datasets.get("variants", {}).get(DEFAULT_PROFILE, {}).get("holdout", {}).get("groups", {}).get("blur 4")),
        ("Open Images verified no-hand controls", "expected_review",
         datasets.get("open-images", {}).get(DEFAULT_PROFILE, {}).get("holdout", {}).get("groups", {}).get("negative")),
    )
    return {name: {
        "reference": reference, "images": group["images"], "ready": group["images_with_ready_region"],
        "review": group["images"] - group["images_with_ready_region"],
        "no_detection": group["images"] - group["images_with_detection"],
    } for name, reference, group in conditions if group}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--dataset", action="append", choices=DATASETS | EXTRA_DATASETS)
    parser.add_argument("--profile", action="append", choices=PROFILES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--variant-subjects-per-view", type=int, default=30)
    args = parser.parse_args()
    if min(args.workers, args.variant_subjects_per_view) < 1:
        parser.error("Worker and variant-subject counts must be positive.")
    report = {"selection_seed": args.seed, "box_iou": 0.5, "datasets": {}}
    if (args.dataset or args.profile) and args.output.is_file():
        report = json.loads(args.output.read_text())
        if report["selection_seed"] != args.seed:
            parser.error("Use the existing report seed or write to a new output file.")
    selected_datasets = args.dataset or DATASETS
    if "variants" in selected_datasets:
        make_variants(args.data, args.seed, args.variant_subjects_per_view)
    for dataset in selected_datasets:
        samples = samples_in(args.data, dataset)
        if dataset in ("smoke", "hagrid") and not samples and not args.dataset:
            continue
        if not samples:
            raise SystemExit(f"No samples for {dataset}. Run bio_scanner.datasets.download_benchmarks first.")
        runs = report["datasets"].get(dataset, {}) if args.profile else {}
        profiles = args.profile or (PROFILES if dataset in ("open-images", "hagrid") else (DEFAULT_PROFILE,))
        for profile in profiles:
            runs[profile] = {}
            for split in sorted({sample.get("split", "examples") for sample in samples}):
                selected = [sample for sample in samples if sample.get("split", "examples") == split]
                if args.workers > 1 and len(selected) >= 64:
                    batches = [(args.data, dataset, selected[i:i + 32]) for i in range(0, len(selected), 32)]
                    with ProcessPoolExecutor(
                        max_workers=args.workers, initializer=worker_init, initargs=(profile,)
                    ) as pool:
                        records = [record for batch in pool.map(worker_batch, batches) for record in batch]
                    result = summarize_samples(selected, records)
                else:
                    detector = MediaPipeDetector.for_profile(model_path(), profile)
                    try:
                        result = evaluate_samples(args.data, dataset, selected, detector)
                    finally:
                        detector.close()
                runs[profile][split] = result
                print(dataset, profile, split, result["summary"], flush=True)
        report["datasets"][dataset] = runs

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["screening_audit"] = screening_audit(report)
    partial = args.output.with_suffix(".tmp")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
