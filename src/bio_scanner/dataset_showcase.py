"""Select source-supported fingertip demonstrations across all local datasets."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import floor, hypot
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import hagrid_native_audit as scanner
from .benchmark import samples_in
from .hagrid_showcase import best_score, jobs as hagrid_jobs, window_specs, write_report
from .nfiq2 import scan_ppi, score, score_photo
from .partial_fingers import foreground
from .pipeline import analyze_image, image_area, load_image
from .spectral import assess, measure
from .texture_audit import MEDAL


REJECTED_IDS = {"1f3588ae-b5c4-495e-878a-358a32d27290", "ae9ff454-b284-4a20-8517-7f5620c9a71b"}
MEDAL_ID = Path(MEDAL).stem
# The user previously pointed out this exposed fingertip on the original medal photo.
REVIEWED_CROPS = {("open-images-native", MEDAL_ID): (.737, .682, .824, .806)}
REFERENCE_DATASETS = {"fingerprint-reference", "fingerprint-reference-full"}


def inventory(root: Path) -> dict[str, list[dict]]:
    datasets = {path.parent.name: json.loads(path.read_text())["samples"]
                for path in sorted(root.glob("*/manifest.json"))}
    full_hands = root / "11k-hands/full-manifest.json"
    if full_hands.is_file():
        datasets["11k-hands"] = json.loads(full_hands.read_text())["samples"]
    smoke = samples_in(root, "smoke")
    if smoke:
        datasets["smoke"] = smoke
    for file in sorted((root / "pad-audit/fnf").glob("*.png")):
        datasets.setdefault("pad-audit", []).append({
            "id": f"fnf-{file.stem}", "file": f"fnf/{file.name}", "label": f"FNF · {file.stem}",
            "group": "Phone fingerphoto reference", "texture_crop": [.24, .21, .76, .71],
        })
    return datasets


def source_kind(dataset: str, sample: dict) -> str:
    group = sample.get("group", "")
    if dataset in REFERENCE_DATASETS:
        return "optical" if group.startswith("Optical scan") else "reference"
    if dataset == "pad-audit" and sample["id"].startswith("fnf-"):
        return "reference"
    if (dataset in {"colfispoof", "variants", "lighting"} or sample.get("view") == "dorsal"
            or group == "Normalized palm crops" or group == "negative"):
        return "control"
    return "photo"


def screening_jobs(root: Path, datasets: dict[str, list[dict]]):
    for dataset, samples in datasets.items():
        if dataset == "hagrid-v2":
            for folder, sample, guide in hagrid_jobs(root / dataset, samples):
                yield folder, dataset, sample, guide
        else:
            for sample in samples:
                yield root / dataset, dataset, sample, None


def pixel_boxes(sample: dict, shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    height, width = shape
    boxes = sample.get("boxes") or [[0., 0., 1., 1.]]
    return [(max(0, round(x * width)), max(0, round(y * height)),
             min(width, round((x + w) * width)), min(height, round((y + h) * height)))
            for x, y, w, h in boxes]


def screen_windows(sample: dict, guide, shape: tuple[int, int]):
    height, width = shape
    if guide:
        yield from ((x, y, side) for x, y, side, _ in window_specs(sample, guide, (width, height)))
        return
    points = sample.get("keypoints") or sample.get("projected_keypoints") or []
    if points:
        for hand in points:
            joints = hand["points"]
            for index in (4, 8, 12, 16, 20):
                if len(joints) <= index or min(joints[index][2], joints[index - 1][2]) <= 0:
                    continue
                x, y = joints[index][:2]
                u, v = joints[index - 1][:2]
                distance = hypot(x - u, y - v)
                if distance >= 22:
                    side = 36 if distance >= 36 else 24
                    yield round((x + u) / 2), round((y + v) / 2), side
        return
    rect = sample.get("texture_crop")
    boxes = [tuple(round(value * size) for value, size in zip(rect, (width, height, width, height)))] if rect else pixel_boxes(sample, shape)
    for left, top, right, bottom in boxes:
        for u in (.29, .5, .71):
            for v in (.22, .44, .67):
                yield round(left + u * (right - left)), round(top + v * (bottom - top)), 36


def photo_matte(rgb: np.ndarray) -> np.ndarray:
    matte, _ = foreground(Image.fromarray(rgb))
    return cv2.erode(matte, np.ones((3, 3), dtype=np.uint8))


def screen(job) -> dict:
    folder, dataset, sample, guide = job
    kind = source_kind(dataset, sample)
    row = {"dataset": dataset, "sample": sample["id"], "kind": kind}
    color = cv2.imread(str(folder / sample["file"]), cv2.IMREAD_COLOR if kind == "photo" else cv2.IMREAD_GRAYSCALE)
    if color is None:
        return {**row, "status": "decode_error"}
    if kind == "control" or sample["id"] in REJECTED_IDS:
        return {**row, "status": "control" if kind == "control" else "user_rejected"}
    rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB) if kind == "photo" else None
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY) if rgb is not None else color
    height, width = gray.shape
    best = None
    for x, y, side in screen_windows(sample, guide, (height, width)):
        left, top = x - side // 2, y - side // 2
        if left < 0 or top < 0 or left + side > width or top + side > height:
            continue
        if rgb is not None and photo_matte(rgb[top:top + side, left:left + side]).mean() < .9:
            continue
        reading = measure(gray[top:top + side, left:left + side])
        if reading["passed"] and reading["stable_center"]:
            strength = float(reading["contrast"] * reading["concentration"] * reading["fit"])
            if best is None or strength > best["strength"]:
                best = {"strength": strength, "center": [x, y]}
    return {**row, "status": "candidate" if best else "no_contained_repeat", "window": best}


def evidence(image: Image.Image, normalized: tuple, kind: str) -> dict | None:
    area = image_area(image, normalized)
    patch = image.crop(area.bounds())
    matte = photo_matte(np.asarray(patch)) if kind == "photo" else None
    if matte is not None and matte.mean() < .94:
        return None
    gray = patch.convert("L")
    reading = assess(np.asarray(gray), (area.x, area.y), None, None, None, details=False)
    support = reading["supported_area_fraction"]
    if support < .12 or reading["corroborated_windows"] < 2:
        return None
    if matte is not None:
        for window in reading["patches"]:
            if window["status"] != "supported":
                continue
            x, y, side = window["x"] - area.x, window["y"] - area.y, window["size_px"]
            if matte[y:y + side, x:x + side].mean() < .96:
                return None
    if kind == "optical":
        quality = score(image, scan_ppi(image), "scan_metadata", capture="contact_scan")
    else:
        quality = score_photo(gray, reading)
    return {"texture_crop": list(normalized), "ridge_support": support,
            "ridge_spacing_px": reading["supported_spacing_px"]["median"], "nfiq": best_score((quality,))}


def inner_rect(region: dict, image: Image.Image) -> tuple | None:
    if region.get("location") != "outlined" or "alignment" not in region:
        return None
    alignment = region["alignment"]
    a, b, c, d, e, f = alignment["to_source"]
    w, h = alignment["width"] / 2, alignment["height"] / 2
    x, y = a * w + b * h + c, d * w + e * h + f
    # Axis-aligned review box inside the oriented pad, with room for the edge mask.
    radius = floor(.34 * min(region["width_px"], region["height_px"]))
    if radius < 18 or not (radius <= x <= image.width - radius and radius <= y <= image.height - radius):
        return None
    return ((x - radius) / image.width, (y - radius) / image.height,
            (x + radius) / image.width, (y + radius) / image.height)


def verify(job) -> dict:
    folder, dataset, sample = job
    image = load_image(folder / sample["file"])
    kind = source_kind(dataset, sample)
    current = {"dataset": dataset, "sample": sample["id"], "kind": kind, "record": sample}
    if kind in {"optical", "reference"}:
        crop = tuple(sample.get("texture_crop") or (.24, .22, .76, .78))
        found = evidence(image, crop, kind)
        return {**current, **(found or {})}
    curated = REVIEWED_CROPS.get((dataset, sample["id"]))
    if curated and (found := evidence(image, curated, kind)):
        return {**current, **found, "reviewed_by_user": True}
    result = analyze_image(image, scanner.detector, pose_refiner=scanner.pose)
    candidates = []
    for hand in result["hands"]:
        if hand["surface"]["view"] == "dorsal":
            continue
        for region in hand["regions"]:
            if region["kind"] != "fingertip" or not region.get("contour"):
                continue
            rect = inner_rect(region, image)
            if rect and (found := evidence(image, rect, kind)):
                candidates.append({**found, "finger": region["name"]})
    best = max(candidates, key=lambda value: (value["ridge_support"], value["nfiq"] or -1), default={})
    return {**current, **best}


def selected_examples(candidates: list[dict], photos: int, references: int) -> list[dict]:
    counted = Counter()
    subjects = set()
    output = []
    for kind, limit in (("photo", photos), ("reference", references), ("optical", references)):
        rows = [row for row in candidates if row["kind"] == kind and "ridge_support" in row]
        rows.sort(key=lambda row: (row.get("reviewed_by_user", False), row["ridge_support"], row["nfiq"] or -1), reverse=True)
        added = 0
        for row in rows:
            sample = row["record"]
            group = (row["dataset"], sample.get("group", "")) if kind == "photo" else (kind,)
            subject = (kind, sample.get("subject", sample["id"])) if kind != "photo" else (
                row["dataset"], sample.get("subject", sample["id"]))
            if subject in subjects or counted[group] >= (3 if kind == "photo" else limit):
                continue
            subjects.add(subject)
            counted[group] += 1
            output.append(row)
            added += 1
            if added == limit:
                break
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/dataset-showcase.json"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--per-dataset", type=int, default=28)
    args = parser.parse_args()
    if min(args.workers, args.per_dataset) < 1:
        parser.error("Worker and review counts must be positive.")
    datasets = inventory(args.data)
    count = sum(map(len, datasets.values()))
    digest = sha256(json.dumps(datasets, sort_keys=True).encode()).hexdigest()
    cache_path = args.output.with_name(args.output.stem + "-screen.json")
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    rows = cache.get("rows") if cache.get("inventory_sha256") == digest else None
    if rows is None:
        rows = []
        cv2.setNumThreads(1)
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for index, row in enumerate(workers.map(screen, screening_jobs(args.data, datasets), chunksize=32), 1):
                rows.append(row)
                if index % 2500 == 0 or index == count:
                    print(f"Screened {index}/{count} originals and controls", flush=True)
        write_report(cache_path, {"inventory_sha256": digest, "rows": rows})
    ranked = defaultdict(list)
    for row in rows:
        if row.get("window"):
            ranked[row["dataset"], row["kind"]].append(row)
    shortlist = set(REVIEWED_CROPS)
    for candidates in ranked.values():
        candidates.sort(key=lambda row: row["window"]["strength"], reverse=True)
        shortlist.update((row["dataset"], row["sample"]) for row in candidates[:args.per_dataset])
    jobs = [(args.data / dataset, dataset, sample) for dataset, samples in datasets.items()
            for sample in samples if (dataset, sample["id"]) in shortlist]
    print(f"Verifying {len(jobs)} crops in the scanner", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=scanner.init_worker) as workers:
        checked = list(workers.map(verify, jobs))
    selected = selected_examples(checked, photos=18, references=4)
    counts = {dataset: dict(Counter(row["status"] for row in rows if row["dataset"] == dataset))
              for dataset in datasets}
    write_report(args.output, {"screened": count, "datasets": counts, "reviewed": len(checked),
                               "selected": selected, "candidates": checked})
    print(f"Selected {len(selected)} examples", flush=True)


if __name__ == "__main__":
    main()
