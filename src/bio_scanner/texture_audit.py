"""Measure local texture on photographic examples and controlled source crops."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import ImageFilter

from .benchmark import samples_in
from .detection import MediaPipeDetector, model_path
from .hand_pose import HandPoseRefiner, pose_model_path
from .pipeline import analyze_image, image_area, load_image
from .texture import scan_texture


MEDAL = "open-images-native/images/24253cd29a433da1.jpg"
THUMB = "open-images-native/images/02c94402476ac94c.jpg"
PHOTO_CASES = (
    ("Thumb screenshot", THUMB, "Thumb"),
    ("Close-up palm", "smoke/left-hand.jpg", "Palm"),
    ("11k Hands control", "11k-hands/images/Hand_0007626.jpg", "Index"),
)
RECTANGLES = (
    ("Medal photo · exposed pad", (.755, .70, .806, .773)),
    ("Medal photo · engraved metal", (.415, .46, .475, .52)),
    ("Medal photo · fabric", (.04, .05, .12, .14)),
    ("Medal photo · background", (.9, .66, .96, .74)),
)


def readout(texture: dict) -> dict:
    return {"status": texture["status"], "candidate_windows": texture.get("candidate_windows", 0),
            "tested_windows": texture["tested_windows"], "strongest": next(iter(texture["windows"]), None)}


def selected(image, coordinates):
    area = image_area(image, coordinates)
    return image.crop(area.bounds()), (area.x, area.y)


def audit_reference_samples(root: Path) -> dict:
    samples = [(file, "Phone fingerphoto", (.24, .21, .76, .71))
               for file in sorted((root / "pad-audit" / "fnf").glob("*.png"))]
    samples.extend((root / "fingerprint-reference" / record["file"], record["group"], (.24, .22, .76, .78))
                   for record in samples_in(root, "fingerprint-reference"))
    groups = {}
    for file, label, coordinates in samples:
        crop, origin = selected(load_image(file), coordinates)
        group = groups.setdefault(label, {"original": Counter(), "blur_4px": Counter(), "cases": []})
        original = readout(scan_texture(crop, origin))
        blurred = readout(scan_texture(crop.filter(ImageFilter.GaussianBlur(4)), origin))
        group["original"][original["status"]] += 1
        group["blur_4px"][blurred["status"]] += 1
        group["cases"].append({"file": file.name, "original": original, "blur_4px": blurred})
    return groups


def audit(root: Path) -> dict:
    detector = MediaPipeDetector.for_profile(model_path(), "balanced")
    pose = HandPoseRefiner(pose_model_path())
    photos = {}
    try:
        for label, file, name in PHOTO_CASES:
            analysis = analyze_image(load_image(root / file), detector, previews=True, pose_refiner=pose)
            region = next(r for hand in analysis["hands"] for r in hand["regions"] if r["name"] == name)
            photos[label] = {
                "image": file, "region": name, "geometry_reasons": region["reasons"],
                "normalized_fingerprint": region["kind"] == "fingertip" and "normalization" in region,
                **readout(region["texture"]),
            }
        medal = load_image(root / MEDAL)
        hand_detection = analyze_image(medal, detector, rotation_retry=detector.detect_view)["status"]
        for label, coordinates in RECTANGLES:
            crop, origin = selected(medal, coordinates)
            photos[label] = {"image": MEDAL, "hand_detection": hand_detection, **readout(scan_texture(crop, origin))}
    finally:
        detector.close()
    return {"photos": photos, "controls": audit_reference_samples(root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/texture-audit.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit(args.data), indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
