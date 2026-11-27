import argparse
import base64
import json
from pathlib import Path
from tempfile import mkdtemp

from PIL import ImageDraw, ImageFont

from bio_scanner.core.detection import DEFAULT_PROFILE, PROFILES, MediaPipeDetector, model_path
from bio_scanner.core.hand_pose import HandPoseRefiner, pose_model_path
from bio_scanner.core.pipeline import analyze_image, load_image, parse_crop


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and screen hands in a photo.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--crop", help="Optional x1,y1,x2,y2 fractions of the image after EXIF rotation.")
    parser.add_argument("--annotated", type=Path, help="Write an image with hand boxes and verdicts.")
    parser.add_argument("--model", type=Path, default=model_path())
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    parser.add_argument("--rotate-on-miss", action="store_true", help="Try ±90° single-frame detection after a miss.")
    parser.add_argument("--regions-dir", type=Path, help="Save source, aligned and normalized eligible fingertip crops.")
    parser.add_argument("--nfiq2", action="store_true", help="Report NFIQ 2 outcomes for fingertip crops.")
    args = parser.parse_args()
    try:
        crop = parse_crop(args.crop) if args.crop is not None else None
        image = load_image(args.image)
        pose_path = pose_model_path()
        pose_refiner = HandPoseRefiner(pose_path) if pose_path.is_file() else None
        detector = MediaPipeDetector.for_profile(args.model, args.profile)
        try:
            result = analyze_image(
                image, detector, crop, previews=args.regions_dir is not None,
                rotation_retry=detector.detect_view if args.rotate_on_miss else None,
                pose_refiner=pose_refiner, score_quality=args.nfiq2,
            )
        finally:
            detector.close()
        if args.annotated:
            draw = ImageDraw.Draw(image)
            line_width = max(2, round(min(image.size) / 300))
            font = ImageFont.load_default(size=max(12, line_width * 4))
            for hand in result["hands"]:
                box = hand["box"]
                x, y = box["x"], box["y"]
                count = len(hand["fingerprint_inputs"])
                color = "#087f48" if count else "#be2634"
                draw.rectangle(
                    (x, y, x + box["width"] - 1, y + box["height"] - 1),
                    outline=color,
                    width=line_width,
                )
                label = f"Eligible fingertips: {count}" if count else "No eligible fingertips"
                draw.text(
                    (x + line_width, y + line_width), label, fill="white", font=font,
                    stroke_width=max(2, line_width // 2), stroke_fill=color,
                )
            image.save(args.annotated)
        if args.regions_dir:
            export_dir = None
            if any(hand["fingerprint_inputs"] for hand in result["hands"]):
                args.regions_dir.mkdir(parents=True, exist_ok=True)
                run = Path(mkdtemp(prefix=f"{args.image.stem[:80]}-", dir=args.regions_dir))
                export_dir = args.regions_dir / run.name
                result["fingerprint_export_dir"] = str(export_dir)
            for index, hand in enumerate(result["hands"], 1):
                for region in hand["regions"]:
                    for stage, record, suffix in (
                        ("source", region.get("source_crop", {}), "png"),
                        ("aligned", region, "jpg"),
                        ("normalized", region.get("normalization", {}), "png"),
                    ):
                        preview = record.pop("preview", None)
                        if preview and export_dir is not None and region["name"] in hand["fingerprint_inputs"]:
                            name = region["name"].lower().replace(" ", "-")
                            path = export_dir / f"hand-{index}-{name}-{stage}.{suffix}"
                            path.write_bytes(base64.b64decode(preview.split(",", 1)[1]))
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
