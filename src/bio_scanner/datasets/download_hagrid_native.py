"""Import selected original HaGRID JPEGs using ranged ZIP reads."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPSConnection, HTTPException
from io import BytesIO
import json
from pathlib import Path
import random
from struct import Struct
from threading import local
from time import sleep
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
from zlib import crc32, decompress

from PIL import Image

from bio_scanner.datasets.download_benchmarks import download


HOST = "rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru"
BASE = f"https://{HOST}/datasets"
FIRST_RELEASE = f"{BASE}/hagrid/hagrid_dataset_new_554800/hagrid_dataset"
SECOND_RELEASE = f"{BASE}/hagrid_v2/hagrid_v2_zip"
ANNOTATIONS = f"{BASE}/hagrid_v2/annotations_with_landmarks/annotations.zip"
ARCHIVES = {
    "one": SECOND_RELEASE, "peace": FIRST_RELEASE, "two_up": FIRST_RELEASE, "palm": FIRST_RELEASE,
    "four": FIRST_RELEASE, "like": FIRST_RELEASE, "little_finger": SECOND_RELEASE,
    "thumb_index": SECOND_RELEASE,
}
LOCAL_HEADER = Struct("<4s5H3I2H")
MIN_SHORT_SIDE = 960
WORKER = local()


class RangeReader:
    """Seekable HTTP range reader for ZIP metadata and complete local records."""

    def __init__(self, url: str):
        self.path = urlsplit(url).path
        self.position = 0
        connection = HTTPSConnection(HOST, timeout=30)
        try:
            connection.request("HEAD", self.path)
            response = connection.getresponse()
            response.read()
            if response.status != 200:
                raise OSError(f"Archive HEAD request returned HTTP {response.status}")
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        finally:
            connection.close()

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, length=-1):
        stop = self.size if length < 0 else min(self.size, self.position + length)
        data = self.range(self.position, stop)
        self.position += len(data)
        return data

    def range(self, start: int, stop: int) -> bytes:
        if stop <= start:
            return b""
        expected_range = f"bytes {start}-{stop - 1}/{self.size}"
        for attempt in range(4):
            connection = getattr(WORKER, "connection", None)
            if connection is None:
                connection = WORKER.connection = HTTPSConnection(HOST, timeout=45)
            try:
                connection.request("GET", self.path, headers={
                    "Range": f"bytes={start}-{stop - 1}", "If-Match": self.etag,
                })
                response = connection.getresponse()
                if response.status != 206 or response.headers["Content-Range"] != expected_range:
                    raise OSError(f"Archive range request returned HTTP {response.status}")
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError("Incomplete ZIP range response")
                return data
            except (HTTPException, OSError):
                connection.close()
                WORKER.connection = None
                if attempt == 3:
                    raise
                sleep(.25 * 2 ** attempt)
        raise AssertionError("Range retry loop did not return")


@dataclass
class Sample:
    record: dict
    member: ZipInfo
    stop: int


def select_rows(labels: dict, members: dict[str, ZipInfo], gesture: str, split: str,
                representative: int, closeups: int, rng: random.Random) -> list[dict]:
    rows = []
    for image_id, label in labels.items():
        if image_id not in members or not label.get("user_id"):
            continue
        boxes = label["bboxes"]
        hand = max((box for box, kind in zip(boxes, label["labels"], strict=True) if kind == gesture),
                   key=lambda box: min(box[2:]), default=None)
        if hand:
            rows.append({"id": image_id, "file": f"images/{gesture}/{image_id}.jpg", "group": gesture,
                         "split": split, "subject": label["user_id"], "boxes": boxes,
                         "labels": label["labels"], "primary_box": boxes.index(hand),
                         "hand_box_short_side_fraction": min(hand[2:])})
    rng.shuffle(rows)
    subjects = set()
    selected = []
    for selection, ordered, limit in (
        ("representative", rows, representative),
        ("large hand", sorted(rows, key=lambda row: -row["hand_box_short_side_fraction"]), closeups),
    ):
        count = 0
        for row in ordered:
            if count >= limit:
                break
            if row["subject"] in subjects:
                continue
            subjects.add(row["subject"])
            selected.append({**row, "selection": selection})
            count += 1
    return selected


def plan(folder: Path, gesture: str, seed: int, limit: int | None = None) -> tuple[RangeReader, list[Sample]]:
    url = f"{ARCHIVES[gesture]}/{gesture}.zip"
    reader = RangeReader(url)
    with ZipFile(reader) as remote:
        entries = sorted(remote.infolist(), key=lambda member: member.header_offset)
        stops = {member.header_offset: after.header_offset for member, after in zip(entries, entries[1:])}
        stops[entries[-1].header_offset] = remote.start_dir
        members = {Path(member.filename).stem: member for member in entries
                   if Path(member.filename).suffix.lower() in (".jpg", ".jpeg")}
    important = gesture in ("one", "peace")
    quotas = (("test", "holdout", 224, 850 if important else 350),
              ("val", "development", 0, 400 if important else 200),
              ("train", "development", 0, 2100 if important else 950))
    output = []
    with ZipFile(folder / "source" / "annotations.zip") as annotations:
        for publisher_split, split, representative, closeups in quotas:
            if limit is not None:
                representative, closeups = min(representative, limit), min(closeups, limit)
            labels = json.loads(annotations.read(f"annotations/{publisher_split}/{gesture}.json"))
            rng = random.Random(f"{seed}:{gesture}:{publisher_split}")
            for row in select_rows(labels, members, gesture, split, representative, closeups, rng):
                entry = members[row["id"]]
                output.append(Sample({**row, "publisher_split": publisher_split}, entry, stops[entry.header_offset]))
    if not output:
        raise ValueError(f"No annotated originals found for {gesture}")
    return reader, output


def original_jpeg(data: bytes, member: ZipInfo) -> bytes:
    fields = LOCAL_HEADER.unpack_from(data)
    if fields[0] != b"PK\x03\x04":
        raise OSError("Invalid ZIP local file header")
    start = LOCAL_HEADER.size + fields[-2] + fields[-1]
    blob = data[start:start + member.compress_size]
    if member.compress_type == ZIP_DEFLATED:
        blob = decompress(blob, -15)
    elif member.compress_type != ZIP_STORED:
        raise OSError("Unexpected ZIP compression method")
    if len(blob) != member.file_size or crc32(blob) != member.CRC:
        raise OSError("Original image failed its ZIP size or CRC check")
    return blob


def extract(folder: Path, reader: RangeReader, sample: Sample, reuse: tuple[Path, ...]) -> dict:
    row, member = sample.record, sample.member
    target = folder / row["file"]
    original = None
    for existing in (target, *(root / (row["id"] + ".jpg") for root in reuse)):
        if existing.is_file() and existing.stat().st_size == member.file_size:
            blob = existing.read_bytes()
            if crc32(blob) == member.CRC:
                original = existing
                break
    else:
        blob = original_jpeg(reader.range(member.header_offset, sample.stop), member)
    with Image.open(BytesIO(blob)) as image:
        width, height = image.size
        if image.format != "JPEG":
            raise OSError("Archive member is not a JPEG")
        image.verify()
    if original != target:
        temp = target.with_suffix(".part")
        temp.write_bytes(blob)
        temp.replace(target)
    _, _, hand_width, hand_height = row["boxes"][row["primary_box"]]
    hand_pixels = round(min(hand_width * width, hand_height * height))
    return {**row, "source_dimensions": [width, height], "hand_box_short_side_px": hand_pixels,
            "label": f"{row['group']} · {width} × {height} · hand {hand_pixels} px",
            "bytes": member.file_size, "archive_crc32": f"{member.CRC:08x}"}


def publish_manifest(folder: Path, manifest: dict) -> None:
    rows, discarded = [], []
    for row in manifest["samples"]:
        (rows if min(row["source_dimensions"]) >= MIN_SHORT_SIDE else discarded).append(row)
    if not rows:
        raise ValueError("No original JPEGs met the minimum source dimensions.")
    counts = dict(Counter(row["group"] for row in rows))
    manifest.update(samples=rows, counts=counts, minimum_source_short_side_px=MIN_SHORT_SIDE,
                    discarded_low_resolution=len(discarded))
    temp = folder / "manifest.tmp"
    temp.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    temp.replace(folder / "manifest.json")
    for row in discarded:
        (folder / row["file"]).unlink(missing_ok=True)
    size = sum(row["bytes"] for row in rows) + (folder / "source" / "annotations.zip").stat().st_size
    print(f"Published {len(rows)} originals and annotations using {size / 1e9:.2f} GB"
          f" and removed {len(discarded)} smaller originals", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/hagrid-v2"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--gestures", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-gb", type=float, default=100)
    parser.add_argument("--limit", type=int, help="Cap each split and selection for a pilot.")
    args = parser.parse_args()
    folder = args.output
    archive = folder / "source" / "annotations.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        if args.annotations:
            archive.hardlink_to(args.annotations.resolve())
        else:
            download(ANNOTATIONS, archive)
    reuse = tuple(folder.parent / name / "images" for name in ("hagrid-native", "hagrid-closeup"))
    selected = {}
    used = archive.stat().st_size
    all_rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for gesture in dict.fromkeys(args.gestures):
            reader, samples = plan(folder, gesture, args.seed, args.limit)
            selected[gesture] = reader.etag
            used += sum(sample.member.file_size for sample in samples)
            if used > args.max_gb * 1_000_000_000:
                raise ValueError(f"Planned originals and annotations exceed {args.max_gb:g} GB")
            (folder / "images" / gesture).mkdir(parents=True, exist_ok=True)
            print(f"{gesture}: fetching {len(samples)} originals, planned running total {used / 1e9:.2f} GB", flush=True)
            pending = workers.map(lambda sample: extract(folder, reader, sample, reuse), samples)
            for index, row in enumerate(pending, 1):
                all_rows.append(row)
                if index % 250 == 0 or index == len(samples):
                    print(f"{gesture}: verified {index}/{len(samples)}", flush=True)
    all_rows.sort(key=lambda row: (row["split"] != "holdout", list(ARCHIVES).index(row["group"]),
                                   row["selection"] != "large hand", -row["hand_box_short_side_px"], row["id"]))
    manifest = {"source": "Official HaGRID archives and HaGRIDv2 annotations", "seed": args.seed,
                "annotations_url": ANNOTATIONS, "archives": {key: {"url": f"{ARCHIVES[key]}/{key}.zip", "etag": etag}
                                                              for key, etag in selected.items()},
                "samples": all_rows}
    publish_manifest(folder, manifest)


if __name__ == "__main__":
    main()
