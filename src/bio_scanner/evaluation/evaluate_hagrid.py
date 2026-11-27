import argparse
import json
import random
from pathlib import Path

from bio_scanner.core.detection import HandDetector, MediaPipeDetector, model_path
from bio_scanner.core.pipeline import analyze_image, load_image


NormalizedBox = tuple[float, float, float, float]


def iou(first: NormalizedBox, second: NormalizedBox) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = width * height
    union = aw * ah + bw * bh - overlap
    return overlap / union if union else 0.0


def compare_boxes(expected: list[NormalizedBox], predicted: list[NormalizedBox]) -> tuple[set[int], set[int]]:
    overlaps = [
        (iou(annotated, detected), i, j)
        for i, annotated in enumerate(expected)
        for j, detected in enumerate(predicted)
    ]
    matched_expected: set[int] = set()
    matched_predicted: set[int] = set()
    for overlap, i, j in sorted(overlaps, key=lambda match: -match[0]):
        if overlap < 0.5:
            break
        if i not in matched_expected and j not in matched_predicted:
            matched_expected.add(i)
            matched_predicted.add(j)
    return set(range(len(expected))) - matched_expected, set(range(len(predicted))) - matched_predicted


def evaluate(detector: HandDetector, images: Path, annotations: Path, limit: int, seed: int) -> dict:
    paths = {
        path.stem: path
        for path in sorted(images.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    labels = {}
    for file in sorted(annotations.rglob("*.json")):
        payload = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for image_id, record in payload.items():
                if image_id in paths and isinstance(record, dict) and "bboxes" in record:
                    labels[image_id] = record
    if not labels:
        raise ValueError("No images matched native HaGRID annotation JSON files by filename stem.")

    sample = sorted(labels)
    random.Random(seed).shuffle(sample)
    sample = sample[:limit]
    true_positives = false_positives = false_negatives = usable = 0
    review = []
    for image_id in sample:
        image = load_image(paths[image_id])
        result = analyze_image(image, detector)
        expected = [tuple(box) for box in labels[image_id]["bboxes"]]
        predicted = []
        for hand in result["hands"]:
            box = hand["box"]
            predicted.append(
                (
                    box["x"] / image.width,
                    box["y"] / image.height,
                    box["width"] / image.width,
                    box["height"] / image.height,
                )
            )
        missed, extra = compare_boxes(expected, predicted)
        true_positives += len(expected) - len(missed)
        false_negatives += len(missed)
        false_positives += len(extra)
        usable += sum(hand["usable_for_roi"] for hand in result["hands"])
        borderline = [i for i, hand in enumerate(result["hands"]) if hand["review_reasons"]]
        if missed or extra or borderline:
            review.append({
                "image_id": image_id,
                "image_path": str(paths[image_id].relative_to(images)),
                "missed_annotation_indices": sorted(missed),
                "extra_detection_indices": sorted(extra),
                "borderline_detection_indices": borderline,
                "annotated_boxes_xywh_normalized": expected,
                "detected_boxes_xywh_normalized": predicted,
            })

    return {
        "images": len(sample),
        "seed": seed,
        "minimum_iou": 0.5,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": true_positives / (true_positives + false_positives)
        if true_positives + false_positives else None,
        "recall": true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else None,
        "detections_screened_usable": usable,
        "image_ids": sample,
        "review": review,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate whole-image boxes against native HaGRID labels.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--model", type=Path, default=model_path())
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    try:
        detector = MediaPipeDetector(args.model)
        try:
            result = evaluate(detector, args.images, args.annotations, args.limit, args.seed)
        finally:
            detector.close()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
