#!/usr/bin/env python3
"""Confirm the frozen matcher on additional subjects; never select parameters here."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from bio_scanner.core.pipeline import load_image
from bio_scanner.evaluation.benchmark import VARIANTS
from bio_scanner.evaluation.reference_matching import changed, summary, trial, write
from bio_scanner.matching.engine import Engine, VERSION
from bio_scanner.matching.reference import pixel_digest
from bio_scanner.quality.nfiq2 import scan_ppi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError("Choose a new output path; existing confirmation is preserved")
    started = monotonic(); root = args.data / "fingerprint-confirmation"
    manifest = json.loads((root / "manifest.json").read_text()); policy = manifest["policy"]
    if policy["engine"] != VERSION: raise ValueError("Confirmation engine differs from the frozen policy")
    enrolled = policy["enrolled_subjects"]; rows = manifest["samples"]
    engine = Engine(args.output.parent / "confirmation-templates"); templates = {}; seen = {}
    try:
        for row in rows:
            image_path = root / row["file"]
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]: raise ValueError("Confirmation source changed")
            image = load_image(image_path); pixels = pixel_digest(image)
            if pixels in seen: raise ValueError("Confirmation contains duplicated decoded image pixels")
            seen[pixels] = row["id"]
            dpi = scan_ppi(image)
            if dpi is None: raise ValueError("A confirmation scan has no DPI metadata")
            templates[row["id"]] = {**row, "dpi": dpi, **engine.extract(image, dpi)}
        refs = [{**templates[row["id"]], "id": str(row["subject"])} for row in rows
                if row["capture"] == 1 and row["subject"] in enrolled]
        engine.gallery(refs); references = {row["id"]: row for row in refs}
        probes = [row for row in rows if row["capture"] in (2, 3, 4)]
        baseline_rows = [trial(engine, templates[row["id"]], row, enrolled, references) for row in probes]
        baseline = summary(baseline_rows, policy["threshold"]); curves = {}; trials = {}
        for family, levels in VARIANTS.items():
            curves[family] = {}; trials[family] = {}
            for level in levels:
                readings = []
                for row in probes:
                    image = load_image(root / row["file"])
                    template = engine.extract(changed(image, family, level), templates[row["id"]]["dpi"])
                    readings.append(trial(engine, template, row, enrolled, references))
                curves[family][str(level)] = summary(readings, policy["threshold"]); trials[family][str(level)] = readings
                print(family, level, curves[family][str(level)], flush=True)
        report = {"engine": VERSION, "policy": policy, "threshold": policy["threshold"], "baseline": baseline,
                  "degradations": curves, "seconds": round(monotonic() - started, 2),
                  "source_manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
                  "scope": "Fixed optical confirmation on 15 additional subjects; no threshold or processing tuning. No ordinary-photo identification claim."}
        write(args.output.parent / "confirmation-trials.json", {"baseline": baseline_rows, "degradations": trials})
        write(args.output, report); print(json.dumps(baseline), flush=True)
    finally: engine.close()


if __name__ == "__main__": main()
