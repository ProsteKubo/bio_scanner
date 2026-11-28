#!/usr/bin/env python3
"""Restore the frozen experiment subsets; download images from their providers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "scripts/data"


def read(name):
    return json.loads((RECIPES / (name + ".json")).read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path, expected=None, check=False):
    if path.is_file():
        if expected and sha(path) != expected:
            raise ValueError(f"Existing input has different bytes: {path}; preserved, not overwritten")
        return
    if check:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".download")
    print(f"Downloading {path}", flush=True)
    try:
        with urlopen(Request(url, headers={"User-Agent": "BIO-Scanner-reproduction/1"}), timeout=60) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    except HTTPError as exc:
        raise RuntimeError(f"Provider returned HTTP {exc.code}: {url}. For Dryad, download the named archive from https://doi.org/10.5061/dryad.612jm649q into {path.parent} and retry. No replacement data will be used.") from exc
    if expected and sha(partial) != expected:
        raise ValueError(f"Provider bytes differ from the frozen checksum: {path}")
    partial.replace(path)


def install_manifest(data, name, manifest):
    path = data / name / "manifest.json"
    if path.exists():
        current = json.loads(path.read_text())
        existing = {r["id"]: r for r in current["samples"]}
        additions = []
        for row in manifest["samples"]:
            if row["id"] not in existing:
                additions.append(row)
                continue
            for key in ("file", "subject", "split", "texture_crop", "group", "view", "side"):
                if key in row and existing[row["id"]].get(key) != row[key]:
                    raise ValueError(f"Existing metadata differs for {name}/{row['id']}: {key}")
        if additions:
            current["samples"].extend(additions)
            path.write_text(json.dumps(current, indent=2) + "\n")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("demo", "quick", "full"), default="demo")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runtime", choices=("podman", "docker"), default="podman")
    parser.add_argument("--image", default="localhost/bio-scanner:latest")
    parser.add_argument("--check", action="store_true", help="Verify existing bytes and metadata without downloading.")
    args = parser.parse_args(); data = args.data.resolve()
    names = ["open-images-native", "open-images-closeup", "pad-audit"]
    if args.profile != "demo":
        names += ["open-images", "fingerprint-reference", "fingerprint-reference-full"]
    if args.profile == "full":
        names += ["11k-hands", "coco-hand"]
    urls = read("open-images-original-urls")
    manifests = {name: read(name) for name in names}
    if args.profile == "demo":
        showcase = json.loads((ROOT / "src/bio_scanner/datasets/showcase.json").read_text())["samples"]
        for name in ("open-images-native", "open-images-closeup"):
            wanted = {r["id"] for r in showcase if r["source_dataset"] == name}
            manifests[name]["samples"] = [r for r in manifests[name]["samples"] if r["id"] in wanted]
    missing_refs = [r for name in names if name.startswith("fingerprint-reference")
                    for r in manifests[name]["samples"] if not (data / name / r["file"]).is_file()]
    archives = read("dryad-files")
    seven = shutil.which("7z") or shutil.which("7zz")
    if missing_refs and not args.check:
        if not seven:
            parser.error("Install 7-Zip (7z/7zz) to extract the controlled reference archives")
        for name in ("DS1.7z", "2D_Database.7z", "2D_and_3D_Fingerprint_Database_License.pdf", "README.md"):
            item = archives[name]
            filename = "license.pdf" if name.endswith(".pdf") else name
            download(item["url"], data / "fingerprint-reference/source" / filename, item["sha256"])
        # Extract each needed archive member once, preserving the publisher's original bytes.
        with tempfile.TemporaryDirectory(prefix="bio-reference-") as temp:
            folder = Path(temp)
            for archive, kind in (("DS1.7z", "contactless"), ("2D_Database.7z", "optical")):
                members = sorted({r["file"].split("/", 1)[1] for r in missing_refs if r["file"].startswith(kind + "/")})
                listing = folder / (kind + "-members.txt"); listing.write_text("\n".join(members) + "\n")
                if members:
                    subprocess.run([seven, "x", "-y", "-bso0", "-bsp0", "-scsUTF-8", "-o" + str(folder / kind),
                                    str(data / "fingerprint-reference/source" / archive), "@" + str(listing)], check=True)
            for dataset in ("fingerprint-reference", "fingerprint-reference-full"):
                if dataset not in manifests:
                    continue
                for row in manifests[dataset]["samples"]:
                    target = data / dataset / row["file"]
                    if not target.exists():
                        source = folder / row["file"]
                        if sha(source) != row["sha256"]:
                            raise ValueError(f"Archive member mismatch: {row['file']}")
                        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    if "11k-hands" in names:
        base = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
        archive = data / "11k-hands/hands.zip"
        download(base + "1KcMYcNJgtK1zZvfl_9sTqnyBUTri2aP2", archive, check=args.check)
        download(base + "1RC86-rVOR8c93XAfM9b9R45L7C2B0FdA", data / "11k-hands/HandInfo.csv", check=args.check)
        with ZipFile(archive) as zipped:
            members = {Path(p).name: p for p in zipped.namelist() if p.endswith(".jpg")}
            # The full hand benchmark needs every original, not only the 238-image pilot.
            for filename, member in members.items():
                target = data / "11k-hands/images" / filename
                if not target.exists():
                    if args.check:
                        raise FileNotFoundError(target)
                    target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(zipped.read(member))
    def prepare(job):
        name, row = job; path = data / name / row["file"]
        if name.startswith("fingerprint-reference") or name == "11k-hands":
            if not path.is_file() or sha(path) != row["sha256"]:
                raise ValueError(f"Missing or changed frozen original: {path}")
            return
        if name.startswith("open-images-"):
            url = urls[row["id"]]
        elif name == "open-images":
            url = "https://open-images-dataset.s3.amazonaws.com/validation/" + Path(row["file"]).name
        elif name == "coco-hand":
            url = "https://s3.amazonaws.com/images.cocodataset.org/val2017/" + Path(row["file"]).name
        else:
            url = row["download"]
        download(url, path, row["sha256"], args.check)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(prepare, [(name, row) for name, manifest in manifests.items() for row in manifest["samples"]]))
    for name, manifest in manifests.items():
        if args.check and not (data / name / "manifest.json").exists():
            raise FileNotFoundError(data / name / "manifest.json")
        if args.check:
            existing = {r["id"] for r in json.loads((data / name / "manifest.json").read_text())["samples"]}
            if any(r["id"] not in existing for r in manifest["samples"]):
                raise ValueError(f"Catalog lacks frozen samples: {name}")
        install_manifest(data, name, manifest)
    # The four public flash/no-flash samples are small independent capture controls.
    for row in read("extra-inputs"):
        target = data / row["file"]
        if "url" in row:
            download(row["url"], target, row["sha256"], args.check)
        elif args.profile == "full":
            if not target.exists() and not args.check:
                if not seven:
                    parser.error("Install 7-Zip for lighting source extraction")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as stream:
                    subprocess.run([seven, "x", "-so", str(data / "fingerprint-reference/source/DS1.7z"), row["member"]], stdout=stream, check=True)
            if not target.is_file() or sha(target) != row["sha256"]:
                raise ValueError(f"Missing/changed lighting input: {target}")
    # Use the existing ZIP-range reader for frozen HaGRID samples; no full gesture archive download.
    hagrid = read("hagrid-v2") if args.profile == "full" else read("showcase-hagrid")
    missing = [r for r in hagrid["samples"] if not (data / "hagrid-v2" / r["file"]).exists()]
    if missing and args.check:
        raise FileNotFoundError(data / "hagrid-v2" / missing[0]["file"])
    if missing:
        code = """import json,hashlib;from pathlib import Path;from zipfile import ZipFile
from bio_scanner.datasets.download_hagrid_native import RangeReader,original_jpeg,LOCAL_HEADER
d=json.loads(Path('/recipes/'+__import__('sys').argv[1]+'.json').read_text())
for gesture in sorted({r['group'] for r in d['samples']}):
 reader=RangeReader(d['archives'][gesture]['url'])
 with ZipFile(reader) as z: members={Path(i.filename).stem:i for i in z.infolist() if i.filename.endswith('.jpg')}
 for r in d['samples']:
  p=Path('/app/data/hagrid-v2')/r['file']
  if r['group']!=gesture or p.exists():continue
  i=members[r['id']];header=LOCAL_HEADER.unpack(reader.range(i.header_offset,i.header_offset+LOCAL_HEADER.size))
  stop=i.header_offset+LOCAL_HEADER.size+header[-2]+header[-1]+i.compress_size
  blob=original_jpeg(reader.range(i.header_offset,stop),i)
  assert hashlib.sha256(blob).hexdigest()==r['sha256'],r['id']
  p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob)
"""
        command = [args.runtime, "run", "--rm"]
        if args.runtime == "podman": command += ["--userns", "keep-id"]
        command += ["--user", f"{os.getuid()}:{os.getgid()}", "--entrypoint", "python", "-v", f"{data}:/app/data:rw",
                    "-v", f"{RECIPES}:/recipes:ro", args.image, "-c", code,
                    "hagrid-v2" if args.profile == "full" else "showcase-hagrid"]
        subprocess.run(command, check=True)
    for row in hagrid["samples"]:
        if sha(data / "hagrid-v2" / row["file"]) != row["sha256"]:
            raise ValueError(f"Changed HaGRID input: {row['id']}")
    # A pre-existing full HaGRID catalog is kept. The frozen subset is enough for the demo/audit.
    if args.check:
        path = data / "hagrid-v2/manifest.json"
        if not path.exists(): raise FileNotFoundError(path)
        present = {r['id'] for r in json.loads(path.read_text())['samples']}
        if any(r['id'] not in present for r in hagrid['samples']): raise ValueError("HaGRID catalog lacks frozen samples")
    install_manifest(data, "hagrid-v2", hagrid)
    if args.profile == "full" and not (data / "hagrid/manifest.json").exists():
        if args.check: raise FileNotFoundError(data / "hagrid/manifest.json")
        command = [args.runtime, "run", "--rm"]
        if args.runtime == "podman": command += ["--userns", "keep-id"]
        command += ["--user", f"{os.getuid()}:{os.getgid()}", "--entrypoint", "python", "-v", f"{data}:/app/data:rw", args.image,
                    "-m", "bio_scanner.datasets.download_benchmarks", "hagrid"]
        subprocess.run(command, check=True)
    smoke = data / "smoke"
    if not args.check:
        smoke.mkdir(parents=True, exist_ok=True)
        for name in ("hands-01-612x612.jpg", "test2.jpg"):
            if not (smoke / name).exists(): shutil.copyfile(ROOT / "examples" / name, smoke / name)
    print(f"Verified frozen {args.profile} inputs in {data}. Existing originals and catalogs were preserved.")


if __name__ == "__main__":
    main()
