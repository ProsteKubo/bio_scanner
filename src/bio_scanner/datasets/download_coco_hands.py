"""Download a COCO-WholeBody validation sample with independent fingertip annotations."""
import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bio_scanner.datasets.download_benchmarks import download, write_manifest


ANNOTATIONS = (
    "https://drive.usercontent.google.com/download?"
    "id=1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb&export=download&confirm=t"
)
IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"


def prepare(folder: Path, seed: int) -> None:
    annotations = folder / "source" / "coco_wholebody_val_v1.0.json"
    download(ANNOTATIONS, annotations)
    source = json.loads(annotations.read_text())
    images = {image["id"]: image for image in source["images"]}
    hands = defaultdict(list)
    for entry in source["annotations"]:
        for side in ("left", "right"):
            key = f"{side}hand"
            if not entry[f"{key}_valid"]:
                continue
            flat = entry[f"{key}_kpts"]
            points = [flat[i:i + 3] for i in range(0, len(flat), 3)]
            hands[entry["image_id"]].append({
                "side": side, "points": points, "box": entry[f"{key}_box"],
            })

    groups = defaultdict(list)
    for image_id, annotations in sorted(hands.items()):
        image = images[image_id]
        max_width = max(max(hand["box"][2:]) for hand in annotations)
        if any(hand["points"][i][2] == 1 for hand in annotations for i in (4, 8, 12, 16, 20)):
            group = "occluded"
        else:
            group = "larger" if max_width >= 80 else "smaller"
        groups[group].append(image_id)

    rng = random.Random(seed)
    samples = []
    for group, group_ids in sorted(groups.items()):
        for image_id in rng.sample(group_ids, min(80, len(group_ids))):
            image = images[image_id]
            width, height = image["width"], image["height"]
            expected = hands[image_id]
            samples.append({
                "id": Path(image["file_name"]).stem, "file": f"images/{image['file_name']}",
                "split": "holdout", "group": group, "keypoints": expected,
                "boxes": [[x / width, y / height, w / width, h / height]
                          for x, y, w, h in (hand["box"] for hand in expected)],
            })

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda sample: download(
            IMAGES + Path(sample["file"]).name, folder / sample["file"],
        ), samples))
    write_manifest(folder, "COCO-WholeBody v1.0 validation with native hand keypoints", seed, samples)
    print(f"{len(samples)} images in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/coco-hand"))
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    prepare(args.output, args.seed)
