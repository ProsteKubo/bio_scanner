"""A frozen, subject-disjoint optical matching pilot using the app's SourceAFIS adapter.

One finger per person keeps this a small controlled experiment. Optical scans are
already fingerprint regions: this does not evaluate hand finding in ordinary photos.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from time import monotonic

from PIL import Image

from bio_scanner.core.pipeline import load_image
from bio_scanner.evaluation.benchmark import VARIANTS, degrade
from bio_scanner.matching.engine import Engine, VERSION
from bio_scanner.quality.nfiq2 import scan_ppi

SEED = 41
FINGER = 2
MIN_THRESHOLD = 40.0


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n"); temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(data):
    folder = data / "fingerprint-reference-full"
    source = folder / "manifest.json"
    rows = [r for r in json.loads(source.read_text())["samples"]
            if r["group"] == "Optical scan (subjects 51-150)" and r["finger"] == FINGER]
    by_subject = {}
    for row in rows:
        subject = row["subject"]
        by_subject.setdefault(subject, {})[row["capture"]] = row
    # Choose subjects by labels, never by scores, detail or successful extraction.
    subjects = sorted(by_subject)
    if len(subjects) != 60 or any(set(by_subject[s]) != {1, 2, 3, 4} for s in subjects):
        raise ValueError("Matching pilot requires the frozen 60-subject, four-capture optical subset")
    # Adapter smoke checks already used 90 and 91. Keep them in development,
    # never in validation/final test, regardless of their observed scores.
    subjects = [s for s in subjects if s not in (90, 91)]
    random.Random(SEED).shuffle(subjects)
    subjects = [90, 91, *subjects]
    splits = {"development": subjects[:30], "validation": subjects[30:45], "test": subjects[45:]}
    records = {}
    all_hashes = {}
    for split, people in splits.items():
        rows = []; duplicates = []
        for subject in people:
            seen = set()
            for capture in (1, 2, 3, 4):
                row = by_subject[subject][capture]
                path = folder / row["file"]
                digest = sha(path)
                if digest in seen:
                    duplicates.append(row["id"]); continue
                seen.add(digest)
                if digest in all_hashes:
                    raise ValueError("Identical images cross finger/subject partitions")
                all_hashes[digest] = split
                rows.append({"id": row["id"], "subject": subject, "finger": FINGER, "capture": capture,
                             "file": "fingerprint-reference-full/" + row["file"], "sha256": digest})
        unknown_count = 10 if split == "development" else 5
        records[split] = {"subjects": people, "enrolled_subjects": people[:-unknown_count],
                          "unknown_subjects": people[-unknown_count:], "rows": rows, "duplicate_captures_excluded": duplicates}
    return {"version": 1, "seed": SEED, "finger": FINGER, "adapter_development_subjects": [90, 91], "source_manifest_sha256": sha(source),
            "engine": VERSION, "minimum_threshold": MIN_THRESHOLD, "splits": records,
            "protocol": "Enrol capture 1, probe independent captures 2-4. Unknown subjects have no gallery entry. Freeze threshold on validation before test. No NFIQ score or photo-bank selection is used.",
            "limits": "These subjects have appeared in earlier project quality studies. Splits are disjoint for this matching pilot; this is not an untouched final evaluation of all project development."}


def prepare(data, record, engine):
    image = load_image(data / record["file"])
    dpi = scan_ppi(image)
    if dpi is None:
        raise ValueError(f"Optical reference has no reliable DPI metadata: {record['id']}")
    return {**record, "dpi": dpi, **engine.extract(image, dpi)}


def trial(engine, template, record, enrolled, references):
    scores = engine.scores(template["template"]) if template["minutiae"] else {}
    # Never report a source image or a byte-identical duplicate as its own reference.
    scores = {key: value for key, value in scores.items() if references[key]["sha256"] != record["sha256"]}
    expected = str(record["subject"]) if record["subject"] in enrolled else None
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    winner = ordered[0] if ordered else None
    return {"sample": record["id"], "subject": record["subject"], "capture": record["capture"],
            "expected": expected, "minutiae": template["minutiae"], "winner": winner,
            "best_score": scores.get(winner), "genuine_score": scores.get(expected), "scores": scores}


def summary(rows, threshold):
    known = [r for r in rows if r["expected"] is not None]; unknown = [r for r in rows if r["expected"] is None]
    impostors = [score for row in rows for key, score in row["scores"].items() if key != row["expected"]]
    accept = lambda row: row["best_score"] is not None and row["best_score"] >= threshold
    correct = sum(r["winner"] == r["expected"] and accept(r) for r in known)
    false_unknown = sum(accept(r) for r in unknown)
    return {"probes": len(rows), "known_probes": len(known), "unknown_probes": len(unknown),
            "known_subjects": len({r["subject"] for r in known}), "unknown_subjects": len({r["subject"] for r in unknown}),
            "extracted": sum(r["minutiae"] > 0 for r in rows), "threshold": threshold,
            "rank1_correct": sum(r["winner"] == r["expected"] for r in known),
            "correct_identifications": correct, "identification_rate": correct / len(known) if known else None,
            "false_identifications": sum(r["winner"] != r["expected"] and accept(r) for r in known),
            "false_nonmatches": sum(r["genuine_score"] is None or r["genuine_score"] < threshold for r in known),
            "genuine_comparisons": len(known), "impostor_comparisons": len(impostors),
            "false_matches": sum(score >= threshold for score in impostors),
            "unknown_false_accepts": false_unknown,
            "unknown_false_accept_rate": false_unknown / len(unknown) if unknown else None}


def changed(image, family, value):
    if family == "scale":
        # Keep physical scale and the comparison grid fixed; only remove sampled detail.
        small = image.resize(tuple(max(1, round(size * value)) for size in image.size), Image.Resampling.LANCZOS)
        return small.resize(image.size, Image.Resampling.LANCZOS)
    return degrade(image.convert("RGB"), family, value).convert("L")


def run(data, output, output_file):
    if output_file.exists():
        raise ValueError("Matching report already exists; choose a new output directory")
    started = monotonic(); p = protocol(data)
    write(output / "matching-protocol.json", p)
    engine = Engine(output / "matching-templates")
    templates = {}; baselines = {}; trials = {}; threshold = None; test_gallery = []
    try:
        for split, config in p["splits"].items():
            for i, row in enumerate(config["rows"], 1):
                templates[row["id"]] = prepare(data, row, engine)
                if i % 30 == 0: print(split, "templates", i, "/", len(config["rows"]), flush=True)
            refs = [{**templates[r["id"]], "id": str(r["subject"]), "sample": r["id"]}
                    for r in config["rows"] if r["capture"] == 1 and r["subject"] in config["enrolled_subjects"]]
            engine.gallery(refs); references = {r["id"]: r for r in refs}
            rows = [trial(engine, templates[r["id"]], r, config["enrolled_subjects"], references)
                    for r in config["rows"] if r["capture"] != 1]
            trials[split] = rows
            if split == "validation":
                negatives = [score for row in rows for key, score in row["scores"].items() if key != row["expected"]]
                threshold = max(MIN_THRESHOLD, max(negatives, default=0) + .000001)
                write(output / "matching-calibration.json", {
                    "threshold": threshold, "maximum_validation_impostor_score": max(negatives, default=None),
                    "rule": "At least 40; above every observed validation impostor score (including unknown-person gallery searches). No test outcomes used.",
                    "summary": summary(rows, threshold), "subjects": config["subjects"]})
            baselines[split] = summary(rows, threshold or MIN_THRESHOLD)
            print(split, baselines[split], flush=True)
            if split == "test": test_gallery = refs
        # Threshold is now frozen; all following changes are predeclared test conditions.
        config = p["splits"]["test"]; references = {r["id"]: r for r in test_gallery}
        curves = {}; degraded_trials = {}
        probes = [r for r in config["rows"] if r["capture"] != 1]
        for family, levels in VARIANTS.items():
            curves[family] = {}; degraded_trials[family] = {}
            for level in levels:
                rows = []
                for row in probes:
                    image = load_image(data / row["file"])
                    template = engine.extract(changed(image, family, level), templates[row["id"]]["dpi"])
                    rows.append(trial(engine, template, row, config["enrolled_subjects"], references))
                curves[family][str(level)] = summary(rows, threshold)
                degraded_trials[family][str(level)] = rows
                print(family, level, curves[family][str(level)], flush=True)
                write(output / "matching-progress.json", {"family": family, "level": level, "elapsed_seconds": round(monotonic() - started)})
        limits = {}
        for family, conditions in curves.items():
            passing = [float(level) for level, s in conditions.items() if s["identification_rate"] >= .5]
            limits[family] = {"strongest_tested_passing": (min(passing) if family in ("scale", "jpeg") else max(passing)) if passing else None,
                              "all_tested_levels_passed": len(passing) == len(conditions), "criterion": "At least 50% correct known-finger identification at the frozen threshold; extraction failures count as failures"}
        calibration = json.loads((output / "matching-calibration.json").read_text())
        report = {"engine": VERSION, "protocol": p, "threshold": threshold, "calibration": calibration,
                  "baseline": baselines, "degradations": curves, "limits": limits,
                  "seconds": round(monotonic() - started, 2), "created_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "Optical-to-optical right-index pilot, gallery of 10 enrolled test people and 5 unknown people. Quality/review ranking is unchanged. No in-the-wild or contactless identification accuracy is claimed."}
        write(output / "matching-trials.json", {"baseline": trials, "degradations": degraded_trials})
        gallery = {"engine": VERSION, "threshold": threshold, "gallery_size_calibrated": 10,
                   "calibration": calibration, "evaluation": baselines["test"],
                   "entries": test_gallery, "samples": config["rows"], "report": str(output_file.name),
                   "scope": report["scope"]}
        write(output / "reference-gallery.json", gallery)
        write(output_file, report)
        return report
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/reference-matching/matching.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output.parent, args.output), indent=2))


if __name__ == "__main__": main()
