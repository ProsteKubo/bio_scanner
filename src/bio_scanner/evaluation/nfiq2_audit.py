"""Compare NFIQ 2 across local fingerprint scans, controlled blur and photo crops."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageFilter

from bio_scanner.evaluation.benchmark import samples_in
from bio_scanner.core.detection import MediaPipeDetector, model_path
from bio_scanner.core.hand_pose import HandPoseRefiner, pose_model_path
from bio_scanner.quality.nfiq2 import scan_ppi, score, score_photo
from bio_scanner.core.pipeline import analyze_image, image_area, load_image
from bio_scanner.quality.spectral import assess
from bio_scanner.evaluation.texture_audit import MEDAL, RECTANGLES


REFERENCE = "fingerprint-reference"
PHOTO_DATASETS = ("iitd-palmprint", "pad-audit", "open-images-native")
IITD_SAMPLES = {"left-052_4", "right-106_1", "right-007_5", "right-078_5"}
MEDAL_ID = Path(MEDAL).stem


def score_rectangle(image: Image.Image, rectangle: tuple[float, float, float, float]) -> dict:
    area = image_area(image, rectangle)
    crop = image.crop(area.bounds()).convert("L")
    spectral = assess(np.asarray(crop), (area.x, area.y), None, None, None, details=False)
    return score_photo(crop, spectral)


def audit(root: Path) -> dict:
    references = samples_in(root, REFERENCE)
    if not references:
        raise ValueError(f"Missing fingerprint reference manifest in {root / REFERENCE}")
    cases: dict[str, list[dict]] = {}

    def record(group: str, sample: str, result: dict, **fields) -> None:
        cases.setdefault(group, []).append({"sample": sample, **fields, **result})

    def record_photo(group: str, sample: str, result: dict, **fields) -> None:
        record(f"{group} · unenhanced", sample, result, **fields)
        if corrected := result.get("lighting_corrected"):
            record(f"{group} · lighting corrected", sample, corrected, **fields)
        if enhanced := result.get("local_contrast"):
            record(f"{group} · ridge-scale local contrast", sample, enhanced, **fields)

    for sample in references:
        image = load_image(root / REFERENCE / sample["file"]).convert("L")
        if sample["group"] == "Optical scan":
            ppi = scan_ppi(image)
            for label, raster, source_ppi, method in (
                ("Optical scans · original", image, ppi, "scan_metadata"),
                ("Optical scans · 2 px blur", image.filter(ImageFilter.GaussianBlur(2)), ppi, "scan_metadata"),
                ("Optical scans · 4 px blur", image.filter(ImageFilter.GaussianBlur(4)), ppi, "scan_metadata"),
                ("Optical scans · half resolution",
                 image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS),
                 ppi / 2 if ppi else None, "half_scan_resolution"),
            ):
                record(label, sample["id"], score(raster, source_ppi, method, capture="contact_scan"))
        elif sample["group"] == "Contactless raw frame":
            result = score_rectangle(image, (.24, .22, .76, .78))
            record_photo("Contactless reference crops", sample["id"], result)

    detector = MediaPipeDetector.for_profile(model_path(), "balanced")
    pose = HandPoseRefiner(pose_model_path())
    photo_images = {}
    try:
        for dataset in PHOTO_DATASETS:
            selected = [sample for sample in samples_in(root, dataset)
                        if (dataset == "pad-audit" or dataset == "iitd-palmprint" and sample["id"] in IITD_SAMPLES
                            or dataset == "open-images-native" and sample["id"] == MEDAL_ID)]
            photo_images[dataset] = len(selected)
            for sample in selected:
                image = load_image(root / dataset / sample["file"])
                analysis = analyze_image(image, detector, previews=True, pose_refiner=pose, score_quality=True)
                named = [region for hand in analysis["hands"] for region in hand["regions"] if "nfiq2" in region]
                for label, regions in (("Named photo fingertips", named),
                                       ("Recovered photo candidates", analysis["partial_fingertips"])):
                    for region in regions:
                        record_photo(label, sample["id"], region["nfiq2"], dataset=dataset, region=region["name"])
                if sample["id"] == MEDAL_ID:
                    pad = (.737, .682, .824, .806)
                    record_photo("Medal · selected fingertip", MEDAL_ID, score_rectangle(image, pad), rectangle=pad)
                    for control, rectangle in RECTANGLES[1:]:
                        record_photo("Medal · nonfinger controls", MEDAL_ID, score_rectangle(image, rectangle),
                                     region=control, rectangle=rectangle)
    finally:
        detector.close()

    groups = {}
    for label, records in cases.items():
        scores = [row["score"] for row in records if row["status"] == "scored"]
        groups[label] = {"inputs": len(records), "scored": len(scores),
                         "median": median(scores) if scores else None,
                         "statuses": dict(Counter(row["status"] for row in records))}
    return {"groups": groups, "photo_images": photo_images, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/nfiq2-audit.json"))
    args = parser.parse_args()
    report = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
