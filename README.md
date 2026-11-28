# BIO Scanner

Find hands and possible fingerprint detail in ordinary photos. The inspector checks every searchable hand and finger in four orientations, compares crop and enhancement variants, and opens the best result it found. Collections use the same browser analysis to create a review order while keeping the originals in place.

This is a FIT VUT BIO project. [Results and benchmarks](benchmarks.md) · [Project documentation](doc/doc.pdf) · [Assignment status](doc/assignment-audit.md)

## 1. Build

Use **Linux x86-64, Python 3.12** and **Podman** (or Docker). Python packages, NFIQ 2, Chromium and the three pretrained models are installed in the image; you do not need a Python environment on the host for the app. The helper scripts use Python's standard library. Controlled fingerprint data extraction also needs **7-Zip** (`7z` or `7zz`) on the host.

Allow **at least 8 GB RAM** for collection ranking; 16 GB is preferable for larger photos. The ranker keeps a 3 GB reserve and waits when there is insufficient free memory. A full benchmark installation also needs tens of GB of disk space for archives, extracted data and the image.

```bash
podman build -t localhost/bio-scanner:latest .
```

The build downloads models and verifies their checksums. Package versions are pinned in [requirements.txt](requirements.txt). SourceAFIS 3.18.1 and its Java adapter are built into the image. No API key or external LLM service is required to analyze photos.

## 2. Download data

For the presentation examples and the ten approved **Showcase** photos:

```bash
python3 scripts/prepare_data.py --profile demo
```

For the short benchmark suite, including controlled fingerprints:

```bash
python3 scripts/prepare_data.py --profile quick
```

For all documentation-table experiments:

```bash
python3 scripts/prepare_data.py --profile full
python3 scripts/prepare_confirmation.py
```

The preparer restores **fixed sample lists, subject partitions and crop coordinates**, then verifies the original bytes with SHA-256. The confirmation helper extracts 60 additional optical scans from the same downloaded archive. `reproduce.py --suite full --download` runs both helpers. Recipes are in [scripts/data](scripts/data). Existing files are reused; conflicting bytes or labels stop preparation.

| Data | What we use it for | Download scope |
| --- | --- | --- |
| [Pexels examples](https://www.pexels.com/) and reviewed Open Images/HaGRID originals | Demo, real-photo controls, Showcase | `demo`: 10 Showcase originals plus the five-photo Pexels collection and four public FNF controls; some photos overlap |
| [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) | Detection against annotated boxes; real-photo texture controls | `quick`: 232 annotated photos and the frozen higher-resolution subsets |
| [Hu/Zhou fingerprint data](https://doi.org/10.5061/dryad.612jm649q) | Optical NFIQ checks, contactless degradation, contrast and scale studies | `quick`: selected originals from `DS1.7z` (5.11 GB) and `2D_Database.7z` (0.61 GB); **DS2 and DS3 are unnecessary** |
| [11k Hands](https://sites.google.com/view/11khands) | Hand side, palm extraction and synthetic degradations | `full`: all 11,076 originals; the pilot and subject splits are fixed |
| [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) | Independent fingertip annotations | `full`: 240 validation photos |
| [HaGRID](https://github.com/hukenovs/hagrid) | Scene-hand detection and native-resolution controls | `full`: v1 sample mirror plus the frozen 256-photo v2 audit and Showcase original; ranged ZIP reads avoid downloading every native archive |

**Dryad access:** its direct download endpoints currently reject automated requests here. Download the two named archives from the linked dataset page into `data/fingerprint-reference/source/`, then repeat the preparer command. It checks the publisher's recorded SHA-256 and extracts only the required members. The page also provides `README.md` and the license; save those there as `README.md` and `license.pdf`. Follow each provider's terms. Downloads can be several GB; the full photo bank is not needed to demonstrate or benchmark the project.

To check existing inputs without downloading or changing them:

```bash
python3 scripts/prepare_data.py --profile quick --check
```

With Docker, pass `--runtime docker --image bio-scanner` to the helper scripts and build that tag instead.

## 3. Run the inspector

On an SSH-only Podman host, first run `sudo loginctl enable-linger "$USER"` so the container survives logout.

```bash
mkdir -p results/review-output results/cache
podman run -d --name bio-scanner-review \
  --userns keep-id --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8000:8000 \
  -v "$PWD/data:/app/data:ro" -v "$PWD/results:/app/results:ro" \
  -v "$PWD/results/review-output:/app/review-output:rw" \
  -v "$PWD/results/cache:/app/review-cache:rw" \
  -e BIO_SCANNER_RANKING_OUTPUT=/app/review-output \
  -e BIO_SCANNER_CACHE_DIR=/app/review-cache \
  localhost/bio-scanner:latest
```

Open **[the inspector](http://127.0.0.1:8000/)** or **[Showcase](http://127.0.0.1:8000/?dataset=showcase)**. Upload a photo or select a dataset image. The current-photo summary updates with that photo's analysis; individual candidate crops remain available for inspection. Use **Show best found** to return to the automatic winner. JSON export includes the chosen crop, method, score and source coordinates.

**Analyze & rank** processes the currently selected dataset and filter. Review groups come first, followed by the selected quality score. Originals are neither moved nor copied. Collection output is saved in the writable review-output folder.

The default build uses the **CPU**. GPU mode requires a separate NVIDIA/EGL runtime setup; setting `BIO_SCANNER_DEVICE=gpu` alone does not provide device access. MediaPipe can use an NVIDIA GPU, while pose refinement, image processing and NFIQ still use the CPU. Existing GPU deployment and cached results on this machine are retained.

## 4. Reproduce results

One entry point runs the documented experiments and exports JSON reports, timings, Markdown results and LaTeX tables:

```bash
python3 scripts/reproduce.py --suite quick
python3 scripts/reproduce.py --suite full --download
```

The verified quick suite took about **3 minutes** here and **5 minutes in a clean Ubuntu KVM VM**. The full suite additionally evaluates every 11k Hands original, all degradation levels, other detector profiles, alignment, fingertip annotations, lighting, repeated contactless captures and the optional optical comparison. Exact timings and installation checks are recorded in [benchmarks.md](benchmarks.md).

The complete **15-step full suite passed in 44 minutes** with six CPU workers. The clean Ubuntu build also passed the browser workflow and verified that a collection result exactly matches direct UI analysis.

Useful options:

```bash
python3 scripts/reproduce.py --suite full --plan
python3 scripts/reproduce.py --suite full --step contrast-development --step contrast-captures
python3 scripts/reproduce.py --suite quick --build --update-docs --pdf
```

Each run gets a **new** `results/reproduce-…/` directory. A nonempty output directory is rejected. `run.json` records the image ID, source hashes, input manifests, exact commands and durations. A stale image or failed experiment stops the run. `--update-docs` updates measured rows under `doc/generated/`; `--pdf` also builds `doc/doc.pdf` using host `pdflatex`. Existing rows that were not rerun remain historical. See [benchmarks.md](benchmarks.md) for coverage, current numbers and limits.

The stage experiments call the app's shared backend functions. **Full photo ranking drives the actual UI in Chromium.** The low-level photo CLI is a stage diagnostic and does not perform the browser's whole automatic search. The long 28 November photo-bank run is archived evidence; the quick/full stage suites do not launch another bank scan or recreate its visual labels.

## Results to inspect

- **Showcase:** 10 approved photos with plausible finger-pad ridges. Best selected photo scores: **23–65**.
- **Exploratory bank:** 9,308 complete UI analyses; 79 photos with numeric NFIQ results. Review found 10 promising, 3 uncertain and 66 wrong-region/material selections. [Examples and decisions](doc/candidate-review.md).
- **Current detection:** 119/249 annotated hands found in 116 held-out Open Images photos (**47.8% recall**, **73.0% precision**).
- **Controlled references:** local contrast scored 12/12 primary held-out contactless crops; raw scored 2/12. Enhancement helps scoring coverage but does not restore absent capture detail.

A high quality score can also come from fabric, hair or other texture. NFIQ is not a matching score.

## Optional reference comparison

The selected-crop panel has **Compare selected crop with references**. It uses SourceAFIS on unenhanced source pixels and leaves photo review ranking unchanged. The optical test is a supporting experiment; ordinary photo comparisons remain diagnostic.

```bash
python3 scripts/reproduce.py --suite full --step matching --output results/reference-matching
```

Restart the app after generating the gallery. The examples then appear under **Controlled captures → Reference matching pilot**. Select an enrolled probe, press **Score optical reference**, then compare. [Protocol and limits](doc/reference-matching-plan.md) · [Measured results](benchmarks.md). A gallery stored elsewhere can be selected with `BIO_SCANNER_REFERENCE_GALLERY`; gallery size is part of its calibration.

## Project files

`src/bio_scanner/core/` holds detection and geometry; `quality/` holds texture, NFIQ and enhancement; `app/` holds the API, browser and collection ranker; `datasets/` and `evaluation/` hold data tools and experiments. Reproduction helpers and frozen data recipes are under `scripts/`. The two supplied demo photos live in `examples/` and seed the Smoke collection during data preparation.

OpenAI Codex (GPT-6) assisted with code, tests, documentation and the public-dataset visual review. The ten Showcase selections were subsequently approved by the student. See [the assignment audit](doc/assignment-audit.md) for remaining delivery work.
