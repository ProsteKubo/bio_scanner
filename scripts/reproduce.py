#!/usr/bin/env python3
"""Run the documented experiments in the project image, without replacing saved runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def steps(suite, workers):
    module = "bio_scanner.evaluation."
    quick = [
        ("detection", module + "benchmark", ["--dataset", "open-images", "--profile", "balanced", "--workers", str(workers)], "benchmark.json"),
        ("nfiq", module + "nfiq2_audit", [], "nfiq2-audit.json"),
        ("enhancement", module + "enhancement_audit", [], "enhancement-audit.json"),
        ("contrast-holdout", module + "contrast_calibration", ["--holdout-strength", "40"], "contrast-holdout.json"),
        ("scale", module + "contrast_calibration", ["--optical-scale-check"], "contrast-scale-check.json"),
    ]
    if suite == "quick":
        return quick
    return [
        ("11k", module + "full_11k", ["--workers", str(workers)], "11k-hands-full.json"),
        ("detection", module + "benchmark", ["--dataset", "open-images", "--dataset", "hagrid", "--dataset", "11k-hands", "--dataset", "variants", "--workers", str(workers)], "benchmark.json"),
        ("alignment", module + "alignment_benchmark", ["--baseline", "/out/benchmark.json"], "alignment-benchmark.json"),
        ("fingertips", module + "fingertip_benchmark", ["--workers", str(workers)], "fingertip-benchmark.json"),
        *quick[1:3],
        ("contrast-development", module + "contrast_calibration", [], "contrast-development.json"),
        quick[3],
        ("contrast-captures", module + "contrast_calibration", ["--holdout-strength", "40", "--all-captures"], "contrast-holdout-all.json"),
        quick[4],
        ("lighting", module + "lighting_audit", [], "lighting-audit.json"),
        ("light-direction", module + "light_direction_audit", [], "light-direction-audit.json"),
        ("hagrid", module + "hagrid_native_audit", ["--workers", str(workers)], "hagrid-v2-audit.json"),
        ("matching", module + "reference_matching", [], "matching.json"),
        ("confirmation", "scripts/matching_confirmation.py", [], "matching-confirmation.json"),
    ]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = [*ROOT.joinpath("src").rglob("*"), *ROOT.joinpath("scripts").rglob("*"),
             ROOT / "requirements.txt", ROOT / "Dockerfile"]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def preflight(data, suite, selected):
    needed = {
        "detection": ["open-images"] if suite == "quick" else ["open-images", "11k-hands", "hagrid"],
        "11k": ["11k-hands"], "alignment": ["open-images", "11k-hands", "hagrid"],
        "fingertips": ["open-images", "11k-hands", "coco-hand", "pad-audit", "hagrid"],
        "nfiq": ["fingerprint-reference", "pad-audit", "open-images-native"],
        "enhancement": ["fingerprint-reference", "open-images-native"],
        "lighting": ["fingerprint-reference", "pad-audit", "open-images-native"],
        "light-direction": ["fingerprint-reference-full", "pad-audit", "open-images-native"],
        "hagrid": ["hagrid-v2"],
        "confirmation": ["fingerprint-confirmation"],
    }
    names = sorted({name for step, *_ in selected for name in needed.get(step, ["fingerprint-reference-full"])})
    fingerprints = {}
    for name in names:
        path = data / name / "manifest.json"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run scripts/prepare_data.py first (see README).")
        payload = json.loads(path.read_text())
        if not payload["samples"]:
            raise ValueError(f"Empty dataset: {path}")
        by_subject = {}
        for row in payload["samples"]:
            photo = (data / row.get("source_dataset", name) / row["file"]).resolve()
            if not photo.is_relative_to(data.resolve()) or not photo.is_file():
                raise ValueError(f"Missing or invalid original: {photo}")
            if "subject" in row and "split" in row:
                by_subject.setdefault(str(row["subject"]), set()).add(row["split"])
        if any(len(splits) > 1 for splits in by_subject.values()):
            raise ValueError(f"Subject overlap across partitions in {name}")
        fingerprints[name] = {"manifest_sha256": digest(path), "samples": len(payload["samples"])}
        recipe = ROOT / "scripts/data" / (name + ".json")
        if recipe.exists():
            current = {row["id"]: row for row in payload["samples"]}
            verified = {}
            for expected in json.loads(recipe.read_text())["samples"]:
                row = current.get(expected["id"])
                if row is None or any(row.get(key) != expected[key] for key in
                                      ("file", "subject", "split", "texture_crop", "boxes") if key in expected):
                    raise ValueError(f"Frozen sample metadata differs: {name}/{expected['id']}; prepare the required profile first")
                actual = digest(data / name / row["file"])
                if actual != expected["sha256"]:
                    raise ValueError(f"Frozen input bytes differ: {name}/{row['id']}")
                verified[row["id"]] = actual
            fingerprints[name]["verified_originals"] = len(verified)
            fingerprints[name]["originals_sha256"] = hashlib.sha256(json.dumps(verified, sort_keys=True).encode()).hexdigest()
    return fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("quick", "full"), default="quick")
    parser.add_argument("--runtime", choices=("podman", "docker"), default="podman")
    parser.add_argument("--image", default="localhost/bio-scanner:latest")
    parser.add_argument("--build", action="store_true", help="Build the current source before running.")
    parser.add_argument("--download", action="store_true", help="Prepare the required public datasets first.")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--step", action="append", help="Run only a named step from the selected suite.")
    parser.add_argument("--plan", action="store_true", help="Print commands without starting experiments.")
    parser.add_argument("--update-docs", action="store_true", help="Install regenerated table fragments in doc/generated.")
    parser.add_argument("--pdf", action="store_true", help="Update tables and compile doc/doc.pdf (requires pdflatex).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    selected = steps(args.suite, args.workers)
    if args.step:
        unknown = set(args.step) - {s[0] for s in selected}
        if unknown:
            parser.error(f"Unknown steps: {sorted(unknown)}")
        selected = [s for s in selected if s[0] in args.step]
    if args.plan:
        for name, module, extra, output in selected:
            entry = module if module.endswith(".py") else "-m " + module
            print(name + ": python " + entry + " " + " ".join(extra) + " --output /out/" + output)
        return
    os.chdir(ROOT)
    if not shutil.which(args.runtime):
        parser.error(f"Install {args.runtime} first")
    if args.build:
        subprocess.run([args.runtime, "build", "-t", args.image, "."], check=True)
    if args.download:
        subprocess.run([sys.executable, "scripts/prepare_data.py", "--profile", args.suite,
                        "--runtime", args.runtime, "--image", args.image, "--data", str(args.data)], check=True)
        if args.suite == "full":
            subprocess.run([sys.executable, "scripts/prepare_confirmation.py", "--data", str(args.data)], check=True)
    datasets = preflight(args.data, args.suite, selected)
    output = (args.output or ROOT / "results" / ("reproduce-" + datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output is not empty: {output}. Choose a new directory to preserve earlier results.")
    output.mkdir(parents=True, exist_ok=True)
    image_id = subprocess.check_output([args.runtime, "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
    # Catch a stale image rather than silently measuring a different checkout.
    probe = "import json,hashlib;from pathlib import Path;print(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
    actual = json.loads(subprocess.check_output([args.runtime, "run", "--rm", "--entrypoint", "python", image_id, "-c", probe]))
    sources = source_hashes()
    expected = {p: h for p, h in sources.items() if p.startswith("src/")}
    if actual != expected:
        parser.error("Image source differs from this checkout. Run again with --build.")
    commit = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
              if shutil.which("git") else None)
    status = {"suite": args.suite, "started_utc": datetime.now(timezone.utc).isoformat(),
              "image": image_id, "source_hashes": sources, "datasets": datasets,
              "git_commit": commit.stdout.strip() if commit is not None and commit.returncode == 0 else None,
              "device": "cpu", "workers": args.workers, "steps": [], "state": "running"}
    status_file = output / "run.json"
    def save():
        status_file.write_text(json.dumps(status, indent=2) + "\n")
    base = [args.runtime, "run", "--rm", "--cpus", str(args.workers), "--memory", "8g"]
    if args.runtime == "podman":
        base += ["--userns", "keep-id"]
    base += ["--user", f"{os.getuid()}:{os.getgid()}", "--entrypoint", "python",
             "-e", "BIO_SCANNER_DEVICE=cpu", "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
             "-v", f"{args.data.resolve()}:/app/data:rw", "-v", f"{output}:/out:rw",
             "-v", f"{ROOT / 'scripts'}:/app/scripts:ro", image_id]
    save()
    try:
        for name, module, extra, filename in selected:
            command = [*base, *([module] if module.endswith(".py") else ["-m", module]), *extra, "--output", "/out/" + filename]
            print(f"Starting {name}; log: {output / (name + '.log')}", flush=True)
            start = time.monotonic()
            record = {"name": name, "command": command, "state": "running"}
            status["steps"].append(record); save()
            with (output / (name + ".log")).open("w") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            record.update(seconds=round(time.monotonic() - start, 2), returncode=process.returncode)
            if process.returncode:
                record["state"] = "failed"
                raise RuntimeError(f"{name} failed; see {output / (name + '.log')}")
            report = json.loads((output / filename).read_text())
            if name == "contrast-development" and report["selected_strength"] != 40:
                record["state"] = "failed"
                raise RuntimeError("Development chose a different strength. Stop and review before evaluating holdout; do not tune on it.")
            record.update(state="complete", report=filename, sha256=digest(output / filename)); save()
            print(f"Finished {name} in {record['seconds']} s", flush=True)
        from report_tables import export, install
        export(output, status)
        if args.update_docs or args.pdf:
            install(output, ROOT / "doc/generated")
        if args.pdf:
            if not shutil.which("pdflatex"):
                raise RuntimeError("Install TeX Live with pdflatex, or omit --pdf; JSON and tables have been preserved")
            for _ in range(2):
                subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=ROOT / "doc", check=True)
            match = re.search(r"Output written on doc\.pdf \((\d+) pages?", ROOT.joinpath("doc/doc.log").read_text())
            if not match or not 1 <= int(match[1]) <= 5:
                raise RuntimeError("Documentation is outside the assignment's 1-5 page limit; review the PDF before submission")
            status["pdf_pages"] = int(match[1])
        status["state"] = "complete"
    except (Exception, KeyboardInterrupt):
        status["state"] = "failed"; save()
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat(); save()
    print(f"Reports, tables, commands and timings: {output}")


if __name__ == "__main__":
    main()
