"""Evaluate every original 11k Hands image with the scanner's default profile."""
import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from bio_scanner.evaluation.benchmark import evaluate_samples, ratio, samples_in
from bio_scanner.core.detection import DEFAULT_PROFILE, MediaPipeDetector, model_path
from bio_scanner.datasets.download_benchmarks import csv_rows


def all_originals(root: Path, seed: int) -> list[dict]:
    folder = root / "11k-hands"
    (folder / "images").mkdir(exist_ok=True)
    rows = list(csv_rows(folder / "HandInfo.csv"))
    splits = {sample["subject"]: sample["split"] for sample in samples_in(root, "11k-hands")}
    remaining = sorted({row["id"] for row in rows} - splits.keys())
    random.Random(seed).shuffle(remaining)
    splits.update((subject, "development" if index % 2 == 0 else "holdout")
                  for index, subject in enumerate(remaining))
    samples = []
    with ZipFile(folder / "hands.zip") as archive:
        members = {Path(name).name: name for name in archive.namelist() if name.endswith(".jpg")}
        for row in rows:
            filename = row["imageName"]
            path = f"images/{filename}"
            if not (folder / path).exists():
                (folder / path).write_bytes(archive.read(members[filename]))
            view, side = row["aspectOfHand"].split()
            samples.append({
                "file": path, "id": Path(filename).stem,
                "subject": row["id"], "view": view, "side": side, "split": splits[row["id"]],
            })
    (folder / "full-manifest.json").write_text(json.dumps({"seed": seed, "samples": samples}))
    return samples


def worker_init() -> None:
    global worker_detector
    worker_detector = MediaPipeDetector.for_profile(model_path(), DEFAULT_PROFILE)


def evaluate_batch(batch: tuple[Path, list[dict]]) -> dict:
    root, samples = batch
    return evaluate_samples(root, "11k-hands", samples, worker_detector)["images"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/11k-hands-full.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    samples = all_originals(args.data, args.seed)
    batches = [(args.data, samples[index:index + 100]) for index in range(0, len(samples), 100)]
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
        for batch_index, results in enumerate(pool.map(evaluate_batch, batches), 1):
            records.update(results)
            if batch_index % 10 == 0 or batch_index == len(batches):
                print(f"{len(records)}/{len(samples)} originals evaluated", flush=True)

    counts = defaultdict(Counter)
    people = defaultdict(set)
    for sample in samples:
        split = sample["split"]
        counts[split].update(records[sample["id"]]["counts"])
        people[split].add(sample["subject"])
    summary = {
        split: {
            "images": values["side_labeled"], "subjects": len(people[split]), **values,
            "detection_rate": ratio(values["images_with_detection"], values["side_labeled"]),
            "region_ready_rate": ratio(values["images_with_ready_region"], values["side_labeled"]),
            "side_accuracy": ratio(values["side_correct"], values["side_labeled"]),
            "surface_accuracy": ratio(values["surface_correct"], values["surface_labeled"]),
        }
        for split, values in counts.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps({"profile": DEFAULT_PROFILE, "seed": args.seed, "summary": summary, "images": records}))
    temp.replace(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
