"""Select local contrast strength on development subjects, then evaluate frozen settings."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image

from bio_scanner.quality.enhancement import CALIBRATED_RMS, lighting_stages, ridge_local_contrast
from bio_scanner.quality.enhancement_study import _compare_variant, _window_comparison
from bio_scanner.evaluation.hagrid_showcase import write_report
from bio_scanner.quality.nfiq2 import NOMINAL_RIDGE_PERIOD_PX, TARGET_PPI, scan_ppi, score
from bio_scanner.core.pipeline import load_image
from bio_scanner.quality.spectral import assess
from bio_scanner.evaluation.texture_audit import MEDAL, RECTANGLES, selected


def evaluate(crop, strengths):
    pixels = np.asarray(crop.convert("L"))
    quality = assess(pixels, (0, 0), None, None, None, details=False)
    record = {"supported_fraction": quality["supported_area_fraction"], "methods": {}}
    spacing = quality.get("supported_spacing_px")
    if not spacing:
        return record
    period = spacing["median"]
    record["spacing_px"] = period
    reference = _window_comparison(pixels, quality)
    images = {"raw": pixels, "lighting": lighting_stages(pixels)["lighting_stack"]}
    for strength in strengths:
        images[str(strength)] = ridge_local_contrast(pixels, period, strength)
    for name, raster in images.items():
        reading = score(Image.fromarray(raster), period * TARGET_PPI / NOMINAL_RIDGE_PERIOD_PX, "ridge_spacing")
        if reading["status"] not in ("scored", "rejected", "too_large", "too_small"):
            raise RuntimeError(f"NFIQ 2 assessment failed: {reading}")
        comparison = _compare_variant(raster, reference)
        record["methods"][name] = {key: reading[key] for key in ("score", "status") if key in reading}
        record["methods"][name].update(matched=comparison["matched_source_windows"],
                                       windows=comparison["source_reference_windows"])
    return record


def summary(rows, name):
    methods = [r["methods"][name] for r in rows if r["methods"]]
    scores = [m["score"] for m in methods if "score" in m]
    deltas = [r["methods"][name]["score"] - r["methods"]["raw"]["score"] for r in rows
              if "score" in r["methods"].get(name, {}) and "score" in r["methods"].get("raw", {})]
    utility = sum(m.get("score", 0) * m["matched"] / m["windows"] for m in methods if m["windows"])
    return {"crops": len(rows), "with_support": len(methods), "scored": len(scores),
            "median_score": median(scores) if scores else None, "paired": len(deltas),
            "median_paired_delta": median(deltas) if deltas else None,
            "matched": sum(m["matched"] for m in methods), "windows": sum(m["windows"] for m in methods),
            # Fixed cohort denominator. Zero utility denotes an unusable trial, not an engine score.
            "mean_usable_score": utility / len(rows)}


def evaluate_sample(sample, *, root, strengths):
    crop, _ = selected(load_image(root / sample["file"]), sample["texture_crop"])
    return {"sample": sample["id"], "subject": sample["subject"], **evaluate(crop, strengths)}


def run(root, phase, strengths, *, all_captures=False):
    samples = json.loads((root / "manifest.json").read_text())["samples"]
    groups = defaultdict(list)
    for row in samples:
        if row["group"] == "Contactless raw frame":
            groups[row["subject"]].append(row)
    cohort = []
    for subject, captures in sorted(groups.items()):
        splits = {r["split"] for r in captures}
        if len(splits) != 1:
            raise ValueError(f"Overlapping partitions for subject {subject}")
        if splits != {phase}:
            continue
        # Choose the primary capture independently of ridge visibility or score.
        ordered = sorted(captures, key=lambda r: r["id"])
        cohort.extend(ordered if all_captures else ordered[:1])
    evaluate_one = partial(evaluate_sample, root=root, strengths=strengths)
    if all_captures:
        with ProcessPoolExecutor(max_workers=3, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            rows = list(pool.map(evaluate_one, cohort))
    else:
        rows = list(map(evaluate_one, cohort))
    if not rows:
        raise ValueError("No contactless subjects in requested split")
    summaries = {name: summary(rows, name) for name in ["raw", "lighting", *map(str, strengths)]}
    return {"split": phase, "subjects": len({r["subject"] for r in rows}), "methods": summaries, "rows": rows}


def optical_scale_check(root):
    """Check the nominal ridge-pitch assumption against independent scan DPI metadata."""
    captures = json.loads((root / "manifest.json").read_text())["samples"]
    subjects = {}
    for row in sorted(captures, key=lambda r: r["id"]):
        if row["group"].startswith("Optical scan") and row["split"] == "holdout":
            subjects.setdefault(row["subject"], row)
    records = []
    for row in subjects.values():
        image = load_image(root / row["file"])
        metadata_ppi = scan_ppi(image)
        crop, _ = selected(image, row["texture_crop"])
        quality = assess(np.asarray(crop.convert("L")), (0, 0), None, None, None, details=False)
        record = {"sample": row["id"], "subject": row["subject"], "scan_ppi": metadata_ppi}
        if metadata_ppi and (spacing := quality.get("supported_spacing_px")):
            implied = spacing["median"] * TARGET_PPI / NOMINAL_RIDGE_PERIOD_PX
            record.update(spacing_px=spacing["median"], implied_ppi=implied,
                          relative_error=implied / metadata_ppi - 1)
        records.append(record)
    errors = [abs(r["relative_error"]) for r in records if "relative_error" in r]
    if not errors:
        raise ValueError("No optical holdout crops with scan DPI and supported spacing")
    return {"subjects": len(records), "comparable": len(errors), "median_absolute_relative_error": median(errors),
            "rows": records}


def scene_checks(data, reports):
    """Re-use previously registered crops, including negative in-scene controls."""
    medal = load_image(data / MEDAL)
    records = []
    for label, rectangle in RECTANGLES:
        crop, _ = selected(medal, rectangle)
        records.append({"scene": label, "rectangle": rectangle, **evaluate(crop, [CALIBRATED_RMS])})
    showcase = json.loads((reports / "hagrid-v2-showcase.json").read_text())
    folder = data / "hagrid-v2"
    manifest = json.loads((folder / "manifest.json").read_text())
    paths = {r["id"]: folder / r["file"] for r in manifest["samples"]}
    for row in showcase["selected"]:
        if rectangle := row.get("texture_crop"):
            crop, _ = selected(load_image(paths[row["sample"]]), rectangle)
            records.append({"scene": "HaGRID", "sample": row["sample"], "rectangle": rectangle,
                            **evaluate(crop, [CALIBRATED_RMS])})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/fingerprint-reference-full"))
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--holdout-strength", type=int, choices=(24, 40, 56))
    phase.add_argument("--scenes", action="store_true")
    phase.add_argument("--optical-scale-check", action="store_true")
    parser.add_argument("--reports", type=Path, default=Path("results"))
    parser.add_argument("--all-captures", action="store_true", help="Evaluate repeated captures of each holdout subject")
    parser.add_argument("--output", type=Path, help="Publish a complete JSON report atomically")
    args = parser.parse_args()
    if args.all_captures and not args.holdout_strength:
        parser.error("--all-captures requires a frozen --holdout-strength")
    if args.optical_scale_check:
        result = optical_scale_check(args.root)
    elif args.scenes:
        result = scene_checks(args.root.parent, args.reports)
    else:
        strengths = [args.holdout_strength] if args.holdout_strength else [24, 40, 56]
        split = "holdout" if args.holdout_strength else "development"
        result = run(args.root, split, strengths, all_captures=args.all_captures)
        if not args.holdout_strength:
            result["selected_strength"] = max(strengths, key=lambda s: result["methods"][str(s)]["mean_usable_score"])
    if args.output:
        write_report(args.output, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
