"""Fetch reproducible local samples for detection and hand region experiments."""
import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


OPEN_IMAGES = "https://storage.googleapis.com/openimages/v5/"
OPEN_IMAGES_IMAGES = "https://open-images-dataset.s3.amazonaws.com/validation/"
HAND_CLASS = "/m/0k65p"
HANDS_SOURCE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
HAND_ARCHIVE = HANDS_SOURCE + "1KcMYcNJgtK1zZvfl_9sTqnyBUTri2aP2"
HAND_LABELS = HANDS_SOURCE + "1RC86-rVOR8c93XAfM9b9R45L7C2B0FdA"
HAGRID_NAME = "hagrid-sample-30k-384p"
HAGRID_ARCHIVE = (
    f"https://huggingface.co/datasets/cj-mills/{HAGRID_NAME}/resolve/main/{HAGRID_NAME}.zip"
)
FNF_SAMPLES = (
    "https://raw.githubusercontent.com/FNFDatabase/Flash-Non-Flash-Fingerphoto-Database/main/sample_images/"
)
PAD_PHOTOS = (
    ("2126879", "Two open palms", 4000), ("8058965", "Raised monochrome palm", 2160),
    ("7298896", "Close-up hand", 4000), ("33554029", "Hand outdoors", 4000),
    ("6642895", "Palm close-up", 3693),
)


def download(url: str, path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".download")
    with urlopen(url, timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
    partial.replace(path)


def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def write_manifest(folder: Path, source: str, seed: int, samples: list[dict]) -> None:
    payload = {"source": source, "seed": seed, "samples": samples}
    (folder / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")


def open_images(folder: Path, seed: int) -> None:
    boxes_file = folder / "source/validation-boxes.csv"
    labels_file = folder / "source/validation-labels.csv"
    download(OPEN_IMAGES + "validation-annotations-bbox.csv", boxes_file)
    download(OPEN_IMAGES + "validation-annotations-human-imagelabels-boxable.csv", labels_file)
    annotated = defaultdict(list)
    excluded = set()
    for row in csv_rows(boxes_file):
        if row["LabelName"] != HAND_CLASS:
            continue
        image_id = row["ImageID"]
        if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
            excluded.add(image_id)
            continue
        x, y = float(row["XMin"]), float(row["YMin"])
        width, height = float(row["XMax"]) - x, float(row["YMax"]) - y
        annotated[image_id].append([x, y, width, height])

    groups = defaultdict(list)
    for image_id, boxes in annotated.items():
        if image_id in excluded:
            continue
        largest = max((w * h) ** 0.5 for _, _, w, h in boxes)
        group = "small" if largest < 0.10 else "medium" if largest < 0.20 else "large"
        groups[group].append(image_id)
    groups["negative"] = sorted({
        row["ImageID"] for row in csv_rows(labels_file)
        if row["LabelName"] == HAND_CLASS and row["Confidence"] == "0"
        and row["ImageID"] not in annotated and row["ImageID"] not in excluded
    })

    rng = random.Random(seed)
    samples = []
    for group, ids in sorted(groups.items()):
        limit = 40 if group == "negative" else 64
        for index, image_id in enumerate(rng.sample(sorted(ids), min(limit, len(ids)))):
            name = f"{image_id}.jpg"
            samples.append({
                "id": image_id, "file": f"images/{name}",
                "group": group, "split": "development" if index % 2 == 0 else "holdout",
                "boxes": annotated.get(image_id, []),
            })
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda sample: download(
            OPEN_IMAGES_IMAGES + Path(sample["file"]).name, folder / sample["file"]
        ), samples))
    write_manifest(folder, "Open Images V7 validation", seed, samples)


def hands_11k(folder: Path, seed: int) -> None:
    archive = folder / "hands.zip"
    labels = folder / "HandInfo.csv"
    download(HAND_LABELS, labels)
    download(HAND_ARCHIVE, archive)
    people = defaultdict(lambda: defaultdict(list))
    for row in csv_rows(labels):
        people[row["id"]][row["aspectOfHand"]].append(row["imageName"])
    rng = random.Random(seed)
    subjects = rng.sample(sorted(people), 60)
    samples = []
    with ZipFile(archive) as source:
        names = {Path(name).name: name for name in source.namelist() if name.endswith(".jpg")}
        (folder / "images").mkdir(exist_ok=True)
        for index, subject in enumerate(subjects):
            for aspect, images in sorted(people[subject].items()):
                filename = rng.choice(sorted(set(images) & names.keys()))
                destination = folder / "images" / filename
                if not destination.exists():
                    destination.write_bytes(source.read(names[filename]))
                view, side = aspect.split()
                samples.append({
                    "id": destination.stem, "file": f"images/{filename}",
                    "subject": subject, "view": view, "side": side,
                    "split": "development" if index % 2 == 0 else "holdout",
                })
    write_manifest(folder, "11k Hands", seed, samples)


def hagrid(folder: Path, seed: int) -> None:
    archive = folder / "source" / f"{HAGRID_NAME}.zip"
    download(HAGRID_ARCHIVE, archive)
    (folder / "images").mkdir(exist_ok=True)
    rng = random.Random(seed)
    samples = []
    with ZipFile(archive) as source:
        member_names = set(source.namelist())
        pattern = f"{HAGRID_NAME}/ann_train_val/"
        annotations = sorted(name for name in member_names if name.startswith(pattern) and name.endswith(".json"))
        for annotation in annotations:
            gesture = Path(annotation).stem
            labels = json.loads(source.read(annotation))
            directory = f"{HAGRID_NAME}/hagrid_30k/train_val_{gesture}"
            ids = sorted(image_id for image_id in labels if f"{directory}/{image_id}.jpg" in member_names)
            for image_id in rng.sample(ids, min(64, len(ids))):
                filename = f"images/{image_id}.jpg"
                path = folder / filename
                if not path.exists():
                    path.write_bytes(source.read(f"{directory}/{image_id}.jpg"))
                samples.append({
                    "id": image_id, "file": filename, "group": gesture, "split": "holdout",
                    "boxes": labels[image_id]["bboxes"],
                })
    if not samples:
        raise ValueError("No HaGRID images matched native annotations.")
    write_manifest(folder, "HaGRID v1 384p mirror", seed, samples)


def pad_audit(folder: Path, seed: int) -> None:
    samples = []
    for image_id, label, width in PAD_PHOTOS:
        file = f"images/pexels-{image_id}.jpg"
        url = (f"https://images.pexels.com/photos/{image_id}/pexels-photo-{image_id}.jpeg"
               f"?auto=compress&cs=tinysrgb&w={width}")
        download(url, folder / file)
        samples.append({
            "id": f"pexels-{image_id}", "file": file, "label": label,
            "source": f"https://www.pexels.com/photo/{image_id}/", "download": url,
        })
    for file in ("1.png", "1_flash.png", "2.png", "2_flash.png", "images_readme.txt"):
        download(FNF_SAMPLES + file, folder / "fnf" / file)
    write_manifest(folder, "Pexels high-resolution open-hand examples", seed, samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=("open-images", "11k-hands", "hagrid", "pad-audit", "all"), default="all", nargs="?",
    )
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    for name, prepare in (
        ("open-images", open_images), ("11k-hands", hands_11k), ("hagrid", hagrid), ("pad-audit", pad_audit),
    ):
        if args.dataset == name or (args.dataset == "all" and name != "hagrid"):
            prepare(args.root / name, args.seed)
            print(args.root / name / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
