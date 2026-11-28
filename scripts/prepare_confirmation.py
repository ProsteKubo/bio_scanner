#!/usr/bin/env python3
"""Extract a predeclared unused optical cohort from the already downloaded archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    archive = args.data / "fingerprint-reference/source/2D_Database.7z"
    expected = json.loads((ROOT / "scripts/data/dryad-files.json").read_text())["2D_Database.7z"]["sha256"]
    if not archive.is_file():
        raise SystemExit("Prepare the controlled reference archives first; see README")
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
    if digest.hexdigest() != expected: raise ValueError("Optical archive checksum differs from the publisher's recorded value")
    policy = json.loads((ROOT / "scripts/data/matching-confirmation-policy.json").read_text())
    seven = shutil.which("7z") or shutil.which("7zz")
    if not seven: raise SystemExit("Install 7-Zip to extract reference samples")
    listing = subprocess.check_output([seven, "l", "-ba", str(archive)], text=True)
    members = re.findall(r"2D Database/(\d+_\d+_\d+\.[bB][mM][pP])", listing)
    selected = []
    for name in members:
        subject, finger, capture = map(int, Path(name).stem.split("_"))
        if subject in policy["subjects"] and finger == policy["finger"]:
            selected.append((subject, capture, name))
    if len(selected) != 60: raise ValueError("Confirmation requires four captures of each of 15 predeclared fingers")
    target = args.data / "fingerprint-confirmation"
    with tempfile.TemporaryDirectory(prefix="bio-confirmation-") as temp:
        folder = Path(temp); manifest = folder / "members.txt"
        manifest.write_text("\n".join("2D Database/" + name for _, _, name in selected) + "\n")
        subprocess.run([seven, "x", "-y", "-bso0", "-bsp0", "-scsUTF-8", "-o" + str(folder / "extracted"),
                        str(archive), "@" + str(manifest)], check=True)
        rows = []
        for subject, capture, name in sorted(selected):
            source = folder / "extracted/2D Database" / name
            content = source.read_bytes(); file = "optical/" + name
            destination = target / file
            if destination.exists() and destination.read_bytes() != content:
                raise ValueError("Existing confirmation image differs; it was not overwritten")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists(): destination.write_bytes(content)
            rows.append({"id": Path(name).stem, "file": file, "subject": subject, "finger": policy["finger"],
                         "capture": capture, "split": "confirmation", "sha256": hashlib.sha256(content).hexdigest()})
    payload = {"source": "Hu/Zhou optical archive; unused-subject confirmation", "policy": policy, "samples": rows}
    path = target / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != payload: raise ValueError("Existing confirmation protocol differs")
    if not path.exists(): path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Prepared {len(rows)} confirmation captures from 15 fixed subjects; threshold is not refitted")


if __name__ == "__main__": main()
