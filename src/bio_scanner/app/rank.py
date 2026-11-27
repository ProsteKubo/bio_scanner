"""Rank a folder of photos by the best source-backed NFIQ 2 score the fingertip analysis recovers.

Every photo gets the same treatment as the web inspector: Balanced hand detection (with
a ±90° retry), fingertip screening and NFIQ 2 scoring, the automatic crop search around
each outlined fingertip, and the selected-crop enhancement study on the best crop. The
photo's rank is the highest NFIQ 2 score in that chain, counting enhancement-study scores
only when the full-grid source-evidence policy accepts the method.

Each photo runs in its own low-priority child process. A scheduler only starts a photo
when its memory estimate fits in the available RAM, and stops the most recently started
child when free memory falls below a reserve, so one hungry photo cannot take down the
machine. Results are appended to ``results.jsonl`` as they finish; re-running the same
command resumes where it stopped. The output lists the original files as symbolic links.
"""

import argparse
import csv
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import atan2, degrees
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time
import traceback

from bio_scanner.quality.enhancement_study import SCORING_POLICY_VERSION
from bio_scanner.quality.usefulness import (
    MIN_SOURCE_SUPPORT, assess_candidate, candidate, candidate_order, record_assessment, summarize,
)

GIB = 1024 ** 3
IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
    ".heic", ".heif",
}
# Deliberately generous admission estimate per child. The close-up hands peaked at 0.4–0.9 GiB
# (polled every 0.25 s), but large photos have been seen near 5 GiB; real peaks are recorded.
BASE_ESTIMATE = 1.2 * GIB
PER_MEGAPIXEL_ESTIMATE = .2 * GIB
FINISHED = {"analyzed", "unreadable"}
EXTRA_SCORES = (("lighting_corrected", "Lighting corrected"), ("local_contrast", "Ridge-scale local contrast"))
# Share of a crop where the spectral check found ridge repetition corroborated across window sizes,
# measured on source pixels. The texture audit's metal and fabric controls reached 3.0% and 1.2%,
# exposed fingertip pads 10–66%. A score on a crop below this has no detectable fingerprint behind it.
MIN_RIDGE_SUPPORT = MIN_SOURCE_SUPPORT


# --------------------------------------------------------------------------- analysis


def search_seed(region: dict):
    """Port of the inspector's fingertipSearchRectangle: center, size and angle of the aligned crop."""
    from bio_scanner.quality.nfiq_search import Crop

    aligned, nfiq = region.get("alignment"), region.get("nfiq2")
    if (not nfiq or nfiq.get("status") == "dorsal" or region.get("location") != "outlined"
            or not aligned or "to_source" not in aligned
            or min(region.get("width_px", 0), region.get("height_px", 0)) < 8):
        return None
    a, b, c, d, e, f = aligned["to_source"]
    x, y = aligned["width"] / 2, aligned["height"] / 2
    return Crop(a * x + b * y + c, d * x + e * y + f, region["width_px"], region["height_px"], degrees(atan2(d, a)))


def landmark_ppi(nfiq: dict) -> float | None:
    if nfiq.get("fallback_landmark_ppi"):
        return nfiq["fallback_landmark_ppi"]
    if nfiq.get("scale_method") == "mediapipe_world_landmarks":
        return nfiq.get("source_ppi")
    return None


def _reading(value: dict, region: str, stage: str, method: str, polygon=None, crop: str | None = None) -> dict | None:
    if not value or value.get("status") != "scored":
        return None
    reading = {"score": value["score"], "minutiae": value.get("fingerjet_minutiae"), "region": region,
               "stage": stage, "method": method, "scale_method": value.get("scale_method"), "counts": True}
    if crop:
        reading["crop"] = crop
    if polygon:
        reading["source_polygon"] = [[round(float(x), 1), round(float(y), 1)]
                                     for x, y in ((p["x"], p["y"]) if isinstance(p, dict) else p for p in polygon)]
    return reading


def _score_set(nfiq: dict, region: str, stage: str, polygon=None, crop: str | None = None) -> list[dict]:
    readings = [_reading(nfiq, region, stage, "Unenhanced", polygon, crop)]
    readings += [_reading(nfiq.get(key, {}), region, stage, label, polygon, crop) for key, label in EXTRA_SCORES]
    return [reading for reading in readings if reading]


def fingertip_regions(result: dict):
    for index, hand in enumerate(result["hands"], 1):
        side = f" ({hand['handedness']})" if hand.get("handedness") else ""
        for region in hand["regions"]:
            if region.get("kind") == "fingertip":
                yield f"Hand {index}{side} · {region['name']}", region
    for region in result["partial_fingertips"]:
        yield region["name"], region


def analyze_photo(path: Path, profile: str = "balanced", rotate_on_miss: bool = True) -> dict:
    """Run detection, crop search and the enhancement study; return every NFIQ 2 score reached."""
    from bio_scanner.core.detection import MediaPipeDetector, model_path
    from bio_scanner.core.hand_pose import HandPoseRefiner, pose_model_path
    from bio_scanner.core.pipeline import InvalidImage, analyze_image, load_image

    started = time.monotonic()
    try:
        image = load_image(path)
    except InvalidImage as exc:
        return {"status": "unreadable", "error": str(exc)}
    pose_path = pose_model_path()
    pose_refiner = HandPoseRefiner(pose_path) if pose_path.is_file() else None
    detector = MediaPipeDetector.for_profile(model_path(), profile)
    try:
        result = analyze_image(
            image, detector, previews=True, pose_refiner=pose_refiner, score_quality=True,
            rotation_retry=detector.detect_view if rotate_on_miss else None,
        )
    finally:
        detector.close()
    detected_seconds = time.monotonic() - started

    readings, regions = [], []
    for label, region in fingertip_regions(result):
        nfiq = region.get("nfiq2") or {}
        summary = {"region": label, "screening": region.get("status"), "nfiq2_status": nfiq.get("status"),
                   "reasons": region.get("reasons", [])}
        found = _score_set(nfiq, label, "Detected crop", region.get("polygon"))
        support = (region.get("texture") or {}).get("spectral_quality", {}).get("supported_area_fraction", 0.)
        for reading in found:
            reading["ridge_support"] = support
            reading["counts"] = reading["counts"] and support >= MIN_RIDGE_SUPPORT
        summary["review_candidate"] = candidate(region, label, scores=found)
        seed = search_seed(region)
        try:
            found += _improve(image, label, region, seed, summary) if seed is not None else []
        except ValueError as exc:  # keep the photo's other fingertips
            summary["error"] = str(exc)
        summary["best_score"] = max((r["score"] for r in found if r["counts"]), default=None)
        summary["best_unverified_score"] = max((r["score"] for r in found if not r["counts"]), default=None)
        regions.append(summary)
        readings += found

    for reading in readings:
        reading["ridges_detected"] = reading.get("ridge_support", 0.) >= MIN_RIDGE_SUPPORT
    # A score where the source shows ridges outranks any score where it does not.
    readings.sort(key=lambda r: (r["ridges_detected"], r["score"], r["minutiae"] or 0), reverse=True)
    counted = [reading for reading in readings if reading["counts"]]
    unverified = [reading for reading in readings if not reading["counts"]]
    review_candidates = [row["review_candidate"] for row in regions]
    return {
        "status": "analyzed",
        "scoring_policy_version": SCORING_POLICY_VERSION,
        "image": result["image"],
        "detection": result["status"],
        "hands": len(result["hands"]),
        "fingertip_regions": len(regions),
        "scored_regions": sum(region["best_score"] is not None for region in regions),
        "nfiq2_scores": len(counted),
        "best": counted[0] if counted else None,
        "top_readings": counted[:10],
        # Higher scores from enhancement methods that did not keep the source ridges; never ranked.
        "unverified_readings": [r for r in sorted(unverified, key=lambda r: r["score"], reverse=True)[:5]
                                if not counted or r["score"] > counted[0]["score"]],
        "regions": regions,
        "review_candidates": review_candidates,
        "usefulness": summarize(review_candidates),
        "seconds": {"detection": round(detected_seconds, 1), "total": round(time.monotonic() - started, 1)},
    }


def _improve(image, label: str, region: dict, seed, summary: dict) -> list[dict]:
    """Crop search around one fingertip, then the enhancement study on its best crop."""
    from bio_scanner.quality.nfiq_search import Crop, search
    from bio_scanner.core.pipeline import ScaleEstimate
    from bio_scanner.app.web import inspect_candidate

    found = []
    ppi = landmark_ppi(region.get("nfiq2") or {})
    method = "mediapipe_world_landmarks" if ppi else None
    searched = search(image, seed, ppi, method, capture="photo")
    for attempt in searched["attempts"]:
        reading = _reading(attempt, label, "Crop search", attempt["processing"], crop=attempt["crop"])
        if reading:
            reading["ridge_support"] = attempt.get("supported_area_fraction", 0.)
            reading["counts"] = reading["ridge_support"] >= MIN_RIDGE_SUPPORT
            found.append(reading)
    best = searched["best"]
    summary["crop_search"] = {"attempts": len(searched["attempts"]), "scored": searched["scored"],
                              "best_crop": best["crop"] if best else None}
    if best:
        for reading in found:
            if reading["stage"] == "Crop search" and reading["crop"] == best["crop"]:
                reading["source_polygon"] = [[round(x, 1), round(y, 1)] for x, y in best["polygon"]]
    source = best["source_crop"] if best else None
    crop = Crop(source["center_x_px"], source["center_y_px"], source["width_px"], source["height_px"],
                source["angle_deg"]) if source else seed
    calibration = ScaleEstimate(ppi / 25.4, method) if ppi else None
    inspected = inspect_candidate(image, crop, calibration)
    polygon = inspected["selected_source_crop"]["polygon"]
    crop_name = best["crop"] if best else "Seed crop"
    support = inspected["texture"]["spectral_quality"].get("supported_area_fraction", 0.)
    study = _score_set(inspected["nfiq2"], label, "Enhancement study", polygon, crop_name)
    for row in inspected["enhancement_study"]["methods"]:
        reading = _reading(row.get("nfiq2"), label, "Enhancement study", row["label"], polygon, crop_name)
        if reading:
            # A filter that did not keep the source ridge windows can make periodic structure that
            # NFIQ 2 rewards (FFT band-pass added 11–22 points on the close-up hands), so only
            # enhancement scores accepted by the full-grid evidence check take part in ranking.
            reading["preservation"] = row.get("comparison", {}).get("preservation")
            reading["counts"] = row.get("selection_eligible") is True
            study.append(reading)
    processed = {"Lighting corrected": "lighting-stack", "Ridge-scale local contrast": "ridge-local-contrast"}
    eligibility = {row["id"]: row.get("selection_eligible") is True for row in inspected["enhancement_study"]["methods"]}
    for reading in study:
        if reading["method"] in processed:
            reading["counts"] = eligibility.get(processed[reading["method"]], False)
        reading["ridge_support"] = support
        reading["counts"] = reading["counts"] and support >= MIN_RIDGE_SUPPORT
    geometry = inspected["selected_source_crop"]
    selected = {**region, "status": "review", "normalization": None,
                "quality_area": {"width_px": geometry["width_px"], "height_px": geometry["height_px"]}}
    # Recommendations follow the actual inspected source crop, never an unverified filter score.
    selected_scores = [reading for reading in found if reading.get("crop") == crop_name]
    improved = candidate(selected, label, quality=inspected["texture"]["spectral_quality"],
                         scores=study + selected_scores, polygon=polygon)
    summary["review_candidate"] = min(
        (summary["review_candidate"], improved), key=lambda c: candidate_order(assess_candidate(c)),
    )
    return found + study


def _worker(path: str, output: str, profile: str, rotate_on_miss: bool) -> None:
    # Let the kernel pick this child first if memory still runs out, and keep the desktop responsive.
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        record = analyze_photo(Path(path), profile, rotate_on_miss)
    except Exception as exc:  # one photo must never stop the batch
        record = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc(limit=8)}
    temporary = Path(output).with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(output)


# --------------------------------------------------------------------------- memory


def available_memory() -> int:
    """MemAvailable, further limited by a cgroup v2 memory limit (for example inside a container)."""
    available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            used = int(Path("/sys/fs/cgroup/memory.current").read_text())
            headroom = int(limit) - used
            available = headroom if available is None else min(available, headroom)
    except (OSError, ValueError):
        pass
    return available if available is not None else 4 * GIB


def _children(pid: int) -> list[int]:
    try:
        return [int(child) for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except (OSError, ValueError):
        return []


def tree_rss(pid: int) -> int:
    """Resident memory of a process and its descendants (the NFIQ 2 engine runs as a grandchild)."""
    total, stack = 0, [pid]
    while stack:
        current = stack.pop()
        try:
            for line in Path(f"/proc/{current}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError):
            continue
        stack += _children(current)
    return total


def megapixels(path: Path) -> float | None:
    from PIL import Image

    try:
        with Image.open(path) as image:
            return image.width * image.height / 1e6
    except Exception:
        return None


def estimate(pixels: float | None) -> int:
    return round(BASE_ESTIMATE + PER_MEGAPIXEL_ESTIMATE * (pixels if pixels is not None else 12))


# --------------------------------------------------------------------------- batch


@dataclass
class Job:
    path: Path
    key: dict
    megapixels: float | None
    estimate: int
    solo: bool = False
    attempts: int = 0
    process: multiprocessing.Process | None = None
    started: float = 0.
    peak: int = 0
    output: Path | None = None
    extra: dict = field(default_factory=dict)


def discover(root: Path, exclude: Path) -> list[Path]:
    if root.is_file():
        return [root]
    found = []
    for folder, directories, files in os.walk(root, followlinks=False):
        current = Path(folder)
        directories[:] = sorted(d for d in directories if (current / d).resolve() != exclude)
        found += [current / name for name in sorted(files) if Path(name).suffix.lower() in IMAGE_SUFFIXES]
    return found


def file_key(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_log(log: Path) -> dict[str, dict]:
    records = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut short by a hard stop
            records[record["path"]] = record
    return records


def _format_bytes(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def _describe(record: dict) -> str:
    if record["status"] != "analyzed":
        return f"{record['status']}: {record.get('error', '')}".strip(": ")
    best = record["best"]
    if best:
        ridges = (f"ridges in {best['ridge_support']:.0%} of crop" if best.get("ridges_detected")
                  else "no source ridges detected")
        return f"NFIQ 2 {best['score']} · {ridges} · {best['region']} · {best['stage']} · {best['method']}"
    if record.get("unverified_readings"):
        top = record["unverified_readings"][0]
        return f"only unverified enhancement scores (best {top['score']}, {top['method']}, {top['preservation']})"
    if not record["hands"] and not record["fingertip_regions"]:
        return "no hands or fingertips found"
    return f"no NFIQ 2 score · {record['fingertip_regions']} fingertip crop(s)"


class Scheduler:
    def __init__(self, jobs: list[Job], args, work: Path, log: Path):
        self.pending = deque(jobs)
        self.total = len(jobs)
        self.done = 0
        self.running: list[Job] = []
        self.args = args
        self.work = work
        self.log = log
        self.context = multiprocessing.get_context("spawn")
        self.reserve = round(args.reserve_gb * GIB)
        self.waiting = False

    def record(self, job: Job, record: dict) -> None:
        record = {**job.key, "megapixels": job.megapixels, "peak_memory_bytes": job.peak or None, **record}
        with self.log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        self.done += 1
        elapsed = time.monotonic() - job.started if job.started else 0
        memory = f", peak {_format_bytes(job.peak)}" if job.peak else ""
        print(f"[{self.done}/{self.total}] {job.path} → {_describe(record)} ({elapsed:.0f} s{memory})", flush=True)

    def start(self, job: Job) -> None:
        job.attempts += 1
        name = sha256(job.key["path"].encode()).hexdigest()[:16]
        job.output = self.work / f"{name}-{os.getpid()}-{job.attempts}.json"
        job.output.unlink(missing_ok=True)
        job.process = self.context.Process(
            target=_worker, args=(str(job.path), str(job.output), self.args.profile, not self.args.no_rotate),
            daemon=True,
        )
        job.started, job.peak = time.monotonic(), 0
        job.process.start()
        self.running.append(job)

    def stop(self, job: Job) -> None:
        job.process.kill()
        job.process.join()
        self.running.remove(job)
        job.output.unlink(missing_ok=True)

    def finish(self, job: Job) -> None:
        self.running.remove(job)
        job.process.join()
        if job.output.is_file():
            record = json.loads(job.output.read_text())
            job.output.unlink()
        else:
            code = job.process.exitcode
            reason = f"signal {-code}" if code is not None and code < 0 else f"exit code {code}"
            record = {"status": "failed", "error": f"analysis process stopped ({reason})"}
        self.record(job, record)

    def poll(self) -> None:
        for job in list(self.running):
            job.peak = max(job.peak, tree_rss(job.process.pid))
            if not job.process.is_alive():
                self.finish(job)
            elif self.args.timeout and time.monotonic() - job.started > self.args.timeout * 60:
                self.stop(job)
                self.record(job, {"status": "failed", "error": f"exceeded {self.args.timeout} min timeout"})

    def protect(self) -> None:
        """Stop the newest child when free memory drops below the reserve."""
        if not self.running or available_memory() >= self.reserve:
            return
        victim = max(self.running, key=lambda job: job.started)
        alone = len(self.running) == 1
        peak = max(victim.peak, tree_rss(victim.process.pid))
        self.stop(victim)
        victim.peak = peak
        if alone:
            self.record(victim, {"status": "out_of_memory", "error": (
                f"used {_format_bytes(peak)} with less than {_format_bytes(self.reserve)} left; "
                "free memory or lower --reserve-gb and re-run")})
        else:
            # Retry later with the whole machine to itself, and remember what it really needed.
            victim.solo, victim.estimate = True, max(victim.estimate, peak * 2)
            self.pending.appendleft(victim)
            print(f"Low memory: paused {victim.path.name} after {_format_bytes(peak)}; it will run alone.", flush=True)

    def admit(self) -> None:
        while self.pending and len(self.running) < self.args.jobs:
            job = self.pending[0]
            if self.running:
                if job.solo or any(other.solo for other in self.running):
                    return
                # Memory the running children may still claim on top of what they hold now.
                claimed = sum(max(0, other.estimate - tree_rss(other.process.pid)) for other in self.running)
                if available_memory() - claimed - job.estimate < self.reserve:
                    return
            elif available_memory() < self.reserve + BASE_ESTIMATE:
                if not self.waiting:
                    print(f"Waiting: only {_format_bytes(available_memory())} RAM available; "
                          f"free some memory to continue.", flush=True)
                self.waiting = True
                return
            self.waiting = False
            self.start(self.pending.popleft())

    def run(self) -> None:
        try:
            while self.pending or self.running:
                self.poll()
                self.protect()
                self.admit()
                time.sleep(.25)
        except KeyboardInterrupt:
            for job in list(self.running):
                self.stop(job)
            print("\nStopped. Finished photos are saved; run the same command again to continue.", flush=True)
            raise SystemExit(130)


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)[:120]


def ordering(record: dict):
    best = record["best"]
    return (not best.get("ridges_detected"), -best["score"], -(best["minutiae"] or 0), -record["scored_regions"],
            record["path"])


def review_ordering(record: dict):
    assessment = record_assessment(record)
    selected = assessment.get("candidate") or {}
    score = selected.get("score")
    return (assessment["priority"], -(score if score is not None else -1),
            -(selected.get("source_support") or 0), record["path"])


def write_outputs(output: Path, records: list[dict], source: Path,
                  link_root: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Write the ranking files and links. ``link_root`` replaces ``source`` in link targets."""
    source = source.resolve()
    for record in records:
        path = Path(record["path"])
        record["original"] = str(link_root / path.relative_to(source)) if link_root and source.is_dir() else (
            str(link_root) if link_root else record["path"])
    ranked = sorted((r for r in records if r["status"] == "analyzed" and r["best"]), key=ordering)
    chosen = {id(record) for record in ranked}
    unscored = sorted((r for r in records if id(r) not in chosen), key=lambda r: r["path"])
    reviewed = sorted(records, key=review_ordering)
    for position, record in enumerate(reviewed, 1):
        record["usefulness"] = record_assessment(record)
        record["review_position"] = position
        group = record["usefulness"]["group"].replace("_", "-")
        record["review_link"] = f"review/{position:04d}_{group}_{_safe_name(Path(record['path']).name)}"
    for folder in ("ranked", "unscored", "review"):
        directory = output / folder
        directory.mkdir(parents=True, exist_ok=True)
        for entry in directory.iterdir():
            if entry.is_symlink():
                entry.unlink()  # only the links this tool made; real files are left alone
    for rank, record in enumerate(ranked, 1):
        record["rank"] = rank
        tier = "ridges" if record["best"].get("ridges_detected") else "noridges"
        record["link"] = (f"ranked/{rank:04d}_{tier}_nfiq{record['best']['score']:03d}_"
                          f"{_safe_name(Path(record['path']).name)}")
    for index, record in enumerate(unscored, 1):
        record["rank"] = None
        record["link"] = f"unscored/{index:04d}_{_safe_name(Path(record['path']).name)}"
    for record in ranked + unscored:
        (output / record["link"]).symlink_to(record["original"])
        (output / record["review_link"]).symlink_to(record["original"])

    with (output / "ranking.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "ridges_detected", "ridge_support", "nfiq2", "minutiae", "region", "stage", "method",
                         "preservation", "crop",
                         "best_unverified", "scored_regions",
                         "fingertip_regions", "hands", "status", "note", "link", "path",
                         "review_position", "review_group", "review_reason"])
        for record in ranked + unscored:
            best = record.get("best") or {}
            support = best.get("ridge_support")
            writer.writerow([record["rank"], best.get("ridges_detected"), None if support is None else round(support, 4),
                             best.get("score"), best.get("minutiae"), best.get("region"),
                             best.get("stage"), best.get("method"), best.get("preservation"), best.get("crop"),
                             max((r["score"] for r in record.get("unverified_readings") or []), default=None),
                             record.get("scored_regions"),
                             record.get("fingertip_regions"), record.get("hands"), record["status"],
                             "" if best else _describe(record), record["link"], record["original"],
                             record["review_position"], record["usefulness"]["group"], record["usefulness"]["reason"]])
    with (output / "review.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["position", "review_group", "reason", "region", "source_measured", "source_support",
                         "nfiq2", "score_method", "scale_method", "rule_version", "link", "path"])
        for record in reviewed:
            assessment = record["usefulness"]
            selected = assessment.get("candidate") or {}
            writer.writerow([record["review_position"], assessment["group"], assessment["reason"],
                             selected.get("label"), selected.get("source_measured"), selected.get("source_support"),
                             selected.get("score"), selected.get("score_method"), selected.get("scale_method"),
                             assessment["rule_version"], record["review_link"], record["original"]])
    (output / "ranking.json").write_text(json.dumps({
        "source": str(link_root or source),
        "note": ("NFIQ 2 on photographs is experimental: ranks order photos for human review and do not "
                 "identify anyone or establish that a crop is a genuine fingerprint."),
        "ranked": ranked, "unscored": unscored,
        "review_order": [{"path": r["original"], "position": r["review_position"],
                          "group": r["usefulness"]["group"], "link": r["review_link"]} for r in reviewed],
    }, indent=2))
    return ranked, unscored


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank every photo in a folder by the best NFIQ 2 score its fingertips reach.")
    parser.add_argument("input", type=Path, help="Folder searched recursively for photos (or a single photo).")
    parser.add_argument("output", type=Path, help="Folder for ranking.csv, ranking.json and the ranked links.")
    parser.add_argument("--manifest", type=Path, help="JSON list of original paths under INPUT to analyze instead of scanning the folder.")
    parser.add_argument("--jobs", type=int, default=0,
                        help="Photos analyzed at once; the memory check can run fewer (default: automatic).")
    parser.add_argument("--reserve-gb", type=float, default=3.,
                        help="RAM always left free for the rest of the computer (default: 3).")
    parser.add_argument("--timeout", type=float, default=0, help="Give up on one photo after this many minutes.")
    parser.add_argument("--profile", default="balanced", choices=("baseline", "full-frame", "balanced"))
    parser.add_argument("--no-rotate", action="store_true", help="Skip the ±90° detection retry after a miss.")
    parser.add_argument("--rerun", action="store_true", help="Analyze again photos already in results.jsonl.")
    parser.add_argument("--link-root", type=Path, help=(
        "Where the input folder lives for whoever opens the links, when it differs from INPUT "
        "(for example the host path of a folder mounted into the container)."))
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"{args.input} does not exist.")
    output = args.output.resolve()
    if args.input.resolve() == output:
        parser.error("Choose an output folder different from the input.")
    output.mkdir(parents=True, exist_ok=True)
    work = output / ".work"
    work.mkdir(exist_ok=True)
    log = output / "results.jsonl"
    if args.rerun:
        log.unlink(missing_ok=True)

    if args.manifest:
        paths = list(dict.fromkeys(Path(path).resolve() for path in json.loads(args.manifest.read_text())))
        if any(not path.is_file() or not path.is_relative_to(args.input.resolve()) for path in paths):
            parser.error("Manifest photos must exist inside the input folder.")
    else:
        paths = discover(args.input, output)
    previous = load_log(log)
    jobs, keep = [], []
    for path in paths:
        key = file_key(path)
        old = previous.get(key["path"])
        if old and old["status"] in FINISHED and old["size"] == key["size"] and old["mtime_ns"] == key["mtime_ns"]:
            keep.append(key["path"])
            continue
        pixels = megapixels(path)
        jobs.append(Job(path, key, round(pixels, 2) if pixels else None, estimate(pixels)))
    if not args.jobs:
        args.jobs = max(1, min(4, (os.cpu_count() or 2) // 4, int((available_memory() - args.reserve_gb * GIB) // (4 * GIB))))
    print(f"{len(paths)} photo(s) under {args.input}: {len(keep)} already analyzed, {len(jobs)} to analyze "
          f"with up to {args.jobs} at once, keeping {args.reserve_gb:g} GiB free "
          f"({_format_bytes(available_memory())} available now).", flush=True)

    Scheduler(jobs, args, work, log).run()

    current = {str(path.resolve()) for path in paths}
    records = [record for path, record in load_log(log).items() if path in current]
    ranked, unscored = write_outputs(output, records, args.input, args.link_root)
    print(f"\n{len(ranked)} photo(s) reached an NFIQ 2 score, {len(unscored)} did not. Results in {output}")
    for record in ranked[:10]:
        print(f"  {record['rank']:>3}. NFIQ 2 {record['best']['score']:>3}  {record['original']}")
    failed = [record for record in unscored if record["status"] not in FINISHED]
    if failed:
        print(f"{len(failed)} photo(s) failed or ran out of memory; re-run the same command to retry them.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
