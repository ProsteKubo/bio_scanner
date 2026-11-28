"""Render measured JSON values as Markdown and LaTeX; never invent absent results."""
import json
from pathlib import Path
import re
from statistics import median


def number(value):
    return "--" if value is None else f"{value:g}"


def percent(value):
    return "--" if value is None else f"{100 * value:.1f}\\,\\%"


def tabular(spec, headers, rows):
    return ("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + " & ".join(headers)
            + " \\\\\n\\midrule\n" + "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def export(output, status):
    output = Path(output)
    tables = output / "tables"; tables.mkdir(exist_ok=True)
    report = {p.stem: json.loads(p.read_text()) for p in output.glob("*.json") if p.name != "run.json"}
    lines = ["# Benchmark results", "", "These are measurements from this run, not unit-test counts.", "",
             "Analysis uses the CPU image. Stage benchmarks share the scanner's backend functions;",
             "they do not replace the full UI search or its photo-bank results.", "",
             "| Step | Seconds | Report |", "| --- | ---: | --- |"]
    for step in status["steps"]:
        lines.append(f"| {step['name']} | {step.get('seconds', '--')} | [{step['report']}]({step['report']}) |")
    lines += ["", "Source hashes, dataset manifests, exact commands and image ID are in [run.json](run.json).", ""]
    def table(name, spec, headers, rows):
        (tables / (name + ".tex")).write_text(tabular(spec, headers, rows))
    macros = {}
    if "benchmark" in report:
        rows = []
        lines += ["## Detection", "", "| Dataset / split | Profile | Images | Precision | Recall |", "| --- | --- | ---: | ---: | ---: |"]
        for dataset in ("open-images", "hagrid"):
            for profile, splits in report["benchmark"]["datasets"].get(dataset, {}).items():
                if "holdout" not in splits:
                    continue
                r = splits["holdout"]["summary"]
                if dataset == "hagrid" and profile != "balanced":
                    continue
                if dataset == "open-images" and profile == "balanced":
                    macros.update(OIRecall=f"{100*r['recall']:.1f}", OIPrecision=f"{100*r['precision']:.1f}",
                                  OIMatched=str(r['matched']))
                rows.append([{"open-images": "Open Images", "hagrid": "HaGRID v1"}[dataset],
                             profile.replace("_", "\\_"), f"{r['images_with_detection']}/{r['images']}",
                             percent(r["precision"]), percent(r["recall"]), "--", "--"])
                lines.append(f"| {dataset} / holdout | {profile} | {r['images']} | {r['precision']} | {r['recall']} |")
        if "11k-hands-full" in report:
            r = report["11k-hands-full"]["summary"]["holdout"]
            rows.append(["11k Hands", "balanced", f"{r['images_with_detection']}/{r['images']}", "--", "--",
                         percent(r["side_accuracy"]), percent(r["surface_accuracy"])])
        table("detection", "llrrrrr", ["Data (held-out)", "Profile", "\\shortstack{Images with\\\\a hand}",
                                      "Precision", "Recall", "\\shortstack{Left/right\\\\accuracy}",
                                      "\\shortstack{Palm/back\\\\accuracy}"], rows)
        variants = report["benchmark"]["datasets"].get("variants", {}).get("balanced", {}).get("holdout")
        if variants:
            rows = []
            families = {"original": "None", "scale": "Downscale", "blur": "Gaussian blur", "jpeg": "JPEG", "smoothing": "Smoothing", "sharpening": "Sharpening"}
            for key, g in variants["groups"].items():
                family = key.split()[0]; level = key.split()[1] if " " in key else "--"
                records = [r for sample_id, r in variants["images"].items() if ("-" + family + "-" + (level if family != "original" else "0")) in sample_id]
                spans = [r["palm_span_px"] for r in records if r.get("palm_span_px") is not None]
                rows.append([families[family], level, round(median(spans)) if spans else "--",
                             g.get("images_with_detection", 0), g.get("side_correct", 0), g.get("surface_correct", 0),
                             g.get("images_with_ready_region", 0), g.get("finger_candidates", 0)])
            table("degradation", "llrrrrrr", ["Degradation", "Level", "Palm span", "Detected", "Side OK", "Palm/back OK", "Palm ROI ready", "Tip candidates"], rows)
            threshold_rows = []
            for family, label in list(families.items())[1:]:
                groups = [(float(k.split()[1]), g) for k, g in variants["groups"].items() if k.startswith(family + " ")]
                cells = []
                for field in ("images_with_detection", "side_correct", "surface_correct", "images_with_ready_region"):
                    passed = [level for level, g in groups if g.get(field, 0) / g["images"] >= .5]
                    if not passed:
                        cells.append("none")
                    else:
                        strongest = min if family in ("scale", "jpeg") else max
                        value = strongest(passed)
                        cells.append(number(value) + (" (all)" if len(passed) == len(groups) else ""))
                threshold_rows.append([label, *cells])
            table("threshold", "lrrrr", ["Degradation", "Detection", "Side", "Palm/back", "Palm ROI ready"], threshold_rows)
    if "nfiq2-audit" in report:
        rows = []
        lines += ["", "## NFIQ 2 on optical reference scans", "", "| Condition | Scored / inputs | Median |", "| --- | ---: | ---: |"]
        for key, r in report["nfiq2-audit"]["groups"].items():
            if not key.startswith("Optical scans"):
                continue
            name = key.split(" · ")[1]
            rows.append([name, f"{r['scored']}/{r['inputs']}", number(r["median"])])
            lines.append(f"| {name} | {r['scored']}/{r['inputs']} | {number(r['median'])} |")
        table("nfiq", "lrr", ["Condition", "Scored", "Median score"], rows)
    if "enhancement-audit" in report:
        refs = report["enhancement-audit"]["references"]
        rows = []
        names = {"blur_sigma_px": "Gaussian blur (px)", "resolution_scale": "Downscale factor", "jpeg_quality": "JPEG quality", "skin_smoothing_sigma": "Bilateral sigma", "unsharp_percent": "Unsharp amount"}
        lines += ["", "## Controlled ridge survival", "", f"{refs['sample_count']} subjects, {refs['supported_source_windows']} fixed source windows. The working criterion is at least 50% retained windows.", "", "| Degradation | Raw limit | Lighting-stack limit |", "| --- | ---: | ---: |"]
        for key, name in names.items():
            raw = refs["thresholds"][key]["raw"]
            curve = raw["curve"]
            rows.append([name, ", ".join(curve), ", ".join(str(r["matches"]) for r in curve.values()), number(raw["level"])])
            lighting = refs["thresholds"][key].get("lighting-stack", {}).get("level")
            lines.append(f"| {name} | {number(raw['level'])} | {number(lighting)} |")
        table("ridge", "llll", ["Degradation", "Tested levels", f"Matches (of {refs['supported_source_windows']})", "Raw limit"], rows)
    if "contrast-holdout" in report:
        rows = []
        lines += ["", "## Frozen local-contrast setting on held-out subjects", "", "| Method | Scored / crops | Median | Retained windows |", "| --- | ---: | ---: | ---: |"]
        for key, label in (("raw", "Unenhanced"), ("lighting", "Lighting stack"), ("40", "Ridge-scale local contrast")):
            r = report["contrast-holdout"]["methods"][key]
            row = [label, f"{r['scored']}/{r['crops']}", number(r["median_score"]), f"{r['matched']}/{r['windows']}"]
            rows.append(row); lines.append("| " + " | ".join(row) + " |")
        table("enhancement", "lrrr", ["Processing", "Scored (1/subject)", "Median", "Windows kept"], rows)
    if "contrast-scale-check" in report:
        r = report["contrast-scale-check"]
        macros["ScaleError"] = f"{100*r['median_absolute_relative_error']:.1f}"
        lines += ["", "## Scale check", "", f"{r['comparable']} optical subjects compared. Median absolute relative scale error: {100*r['median_absolute_relative_error']:.1f}%.", ""]
    if "contrast-development" in report:
        r = report["contrast-development"]
        lines += ["", "## Development selection", "", f"Selected contrast RMS: {r['selected_strength']} from 24, 40 and 56, using {len(r['rows'])} development subjects.", "",
                  "| Setting | Mean usable score |", "| --- | ---: |"]
        for key in ("24", "40", "56"):
            lines.append(f"| {key} | {r['methods'][key]['mean_usable_score']:.2f} |")
    if "contrast-holdout-all" in report:
        r = report["contrast-holdout-all"]
        lines += ["", "## Repeated captures on held-out subjects", "", f"{r['subjects']} subjects; repeated captures are not independent people.", "",
                  "| Method | Scored / captures | Median | Retained windows |", "| --- | ---: | ---: | ---: |"]
        for key, name in (("raw", "Unenhanced"), ("lighting", "Lighting stack"), ("40", "Local contrast")):
            m = r["methods"][key]
            lines.append(f"| {name} | {m['scored']}/{m['crops']} | {number(m['median_score'])} | {m['matched']}/{m['windows']} |")
    if "matching" in report:
        m = report["matching"]; clean = m["baseline"]["test"]
        macros.update(MatchThreshold=number(m["threshold"]), MatchCorrect=str(clean["correct_identifications"]), MatchKnown=str(clean["known_probes"]))
        rows = [["Original", "--", f"{clean['correct_identifications']}/{clean['known_probes']}", f"{clean['unknown_false_accepts']}/{clean['unknown_probes']}"]]
        lines += ["", "## Controlled reference matching", "", f"{m['engine']}; validation-selected threshold {m['threshold']:g}. Gallery: 10 enrolled test subjects; 5 unknown test subjects.", "",
                  "| Condition | Correct known-finger identifications | Unknown accepts |", "| --- | ---: | ---: |",
                  f"| Original | {clean['correct_identifications']}/{clean['known_probes']} | {clean['unknown_false_accepts']}/{clean['unknown_probes']} |"]
        names = {"scale": "Resolution factor", "blur": "Blur sigma (px)", "jpeg": "JPEG quality", "smoothing": "Box smoothing radius", "sharpening": "Unsharp amount"}
        for family, conditions in m["degradations"].items():
            values = list(conditions)
            successes = [str(r["correct_identifications"]) for r in conditions.values()]
            unknown = [str(r["unknown_false_accepts"]) for r in conditions.values()]
            rows.append([names[family], ", ".join(values), ", ".join(successes), ", ".join(unknown)])
            for level, r in conditions.items():
                lines.append(f"| {names[family]} {level} | {r['correct_identifications']}/{r['known_probes']} | {r['unknown_false_accepts']}/{r['unknown_probes']} |")
        table("matching", "llll", ["Condition", "Levels", "Correct (of 30)", "Unknown accepts (of 15)"], rows)
        lines += ["", "Repeated captures and degraded versions share subjects. This small optical pilot does not establish contactless or ordinary-photo identification accuracy. Pair errors, extraction coverage and the frozen subject protocol are in matching.json."]
    lines += ["", "## Scope", "", "Reference identification is evaluated only when the matching experiment is included. NFIQ measures quality,",
              "and the ridge comparison measures preservation of the same source pattern.",
              "The 28 November photo-bank scan and its visual review are separate archived evidence;",
              "these short stage experiments do not rerun that scan or regenerate human review labels.", ""]
    (output / "benchmarks.md").write_text("\n".join(lines))
    (tables / "metrics.tex").write_text("".join("\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in macros.items()))


def install(output, destination):
    """Update measured rows without relabeling the remaining historical rows as fresh."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    for path in Path(output).joinpath("tables").glob("*.tex"):
        target = destination / path.name
        text = path.read_text()
        if (target.exists() and path.name == "detection.tex"
                and target.read_text().split("\\midrule", 1)[0] == text.split("\\midrule", 1)[0]):
            fresh = {tuple(line.split(" & ")[:2]): line for line in text.splitlines() if " & " in line and not line.startswith("Data (")}
            old = target.read_text().splitlines(); seen = set(); merged = []
            for line in old:
                key = tuple(line.split(" & ")[:2])
                if key in fresh:
                    merged.append(fresh[key]); seen.add(key)
                elif line == "\\bottomrule":
                    merged.extend(value for key, value in fresh.items() if key not in seen)
                    merged.append(line)
                else:
                    merged.append(line)
            text = "\n".join(merged) + "\n"
        elif target.exists() and path.name == "metrics.tex":
            pattern = r"\\newcommand\{\\(\w+)\}\{([^}]*)\}"
            values = dict(re.findall(pattern, target.read_text())); values.update(re.findall(pattern, text))
            text = "".join("\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in values.items())
        target.write_text(text)
