# Benchmarks — 28 November 2026

The **complete 15-step suite passed in 44.1 minutes** on 28 November. It used frozen inputs, image `3041871e1950` and a six-CPU limit. These stage experiments share the app's backend; their timings are not full browser-search throughput. The earlier quick run took 176 seconds on the host; the clean Ubuntu VM took 288 seconds.

## Full reproduction

Repository cleanup after this run removed the retired LLM tools and unused benchmark HTTP endpoints. Analysis code, model weights and the frozen reports are unchanged. The rebuilt app passed 124 remaining unit tests and the full browser workflow, including the unchanged Showcase winner and reference-comparison scores.

| Experiment | Fixed inputs | Seconds | Measured result |
| --- | --- | ---: | --- |
| [All 11k Hands originals](doc/benchmarks/2026-11-28/full/11k-hands-full.json) | 11,076 images, 190 people | 652.87 | Held-out: 99.4% detected, 97.7% left/right, 97.6% palm/back; 4,855/5,654 palm-ready |
| [Detector profiles and degradations](doc/benchmarks/2026-11-28/full/benchmark.json) | 232 Open Images, 1,152 HaGRID v1, 238 pilot hands, 1,260 variants | 452.3 | Open Images: 47.8% recall / 73.0% precision; HaGRID: 96.6% / 83.8% |
| [Alignment and rotation retries](doc/benchmarks/2026-11-28/full/alignment-benchmark.json) | 30 controlled originals, five angles; missed-scene controls | 143.52 | 29–30/30 detected per angle; median alignment error 0.65–2.12 degrees |
| [Fingertip localisation](doc/benchmarks/2026-11-28/full/fingertip-benchmark.json) | 240 COCO photos plus fixed controls | 196.24 | Paired median error: 7.03 → 4.79 px on 113 tips; no fingerprint export from the 238-image 11k pilot |
| [NFIQ 2 audit](doc/benchmarks/2026-11-28/full/nfiq2-audit.json) | 24 optical scans plus photo diagnostics | 86.75 | 24/24 originals score, median 70.5; blur sigma 4: 0/24 |
| [Ridge survival and filters](doc/benchmarks/2026-11-28/full/enhancement-audit.json) | 6 subjects, 18 source windows | 24.12 | Blur boundary: raw sigma 3 → lighting sigma 4; downscale boundary stays ×0.25 |
| [Contrast setting selection](doc/benchmarks/2026-11-28/full/contrast-development.json) | 38 development subjects, RMS 24/40/56 | 177.55 | RMS 40 remains selected; utility 31.23 / 31.67 / 30.87 |
| [Primary held-out contrast check](doc/benchmarks/2026-11-28/full/contrast-holdout.json) | 12 subjects, first capture each | 38.22 | Raw 2/12 → lighting 9/12 → local contrast 12/12 score |
| [Repeated held-out captures](doc/benchmarks/2026-11-28/full/contrast-holdout-all.json) | 243 captures from the same 12 subjects | 327.08 | Raw 78/243 → lighting 220/243 → local contrast 243/243 score |
| [Optical scale check](doc/benchmarks/2026-11-28/full/contrast-scale-check.json) | 15 subjects with DPI metadata | 4.94 | Nominal ridge normalisation: 22.8% median absolute relative error |
| [Lighting and preservation](doc/benchmarks/2026-11-28/full/lighting-audit.json) | 50 subjects, five lighting conditions | 49.11 | Deep shadow: 202/250 raw source windows retained; 213/250 after local contrast |
| [Lighting/processing order](doc/benchmarks/2026-11-28/full/light-direction-audit.json) | 12 held-out subjects, four conditions, six paths | 276.23 | Deep shadow: 0/12 raw → 11/12 contrast scores; scene sharpening reduced matches 46 → 44 |
| [Native-resolution scene audit](doc/benchmarks/2026-11-28/full/hagrid-v2-audit.json) | 128 representative + 128 large-hand photos | 114.81 | large hand: 127/128 labelled hands found, 3 photos scored; representative: 156/159 labelled hands found, 0 photos scored |
| [Optional optical comparison](doc/benchmarks/2026-11-28/full/matching.json) | 60 subjects; 30 development / 15 validation / 15 test | 53.19 | 30/30 correct enrolled probes; 0/15 unknown accepts at fixed threshold 40 |
| [Frozen optical confirmation](doc/benchmarks/2026-11-28/full/matching-confirmation.json) | 15 additional people, 60 scans; no retuning | 47.62 | 30/30 correct enrolled probes; 0/15 unknown accepts at the same threshold |

All rows above were rerun. Earlier reports remain available for history; rerunning previously used data does not turn it into an unseen final test. The additional optical confirmation alone uses the predeclared, previously unused Hu/Zhou subjects 51–65.

## Quality and preservation

NFIQ scores below describe different scored subsets; medians cannot by themselves establish a paired improvement.

| Optical condition | Scored | Median among scored |
| --- | ---: | ---: |
| Original | 24/24 | 70.5 |
| Gaussian blur σ=2 px | 24/24 | 62.5 |
| Gaussian blur σ=4 px | 0/24 | — |
| Half resolution | 24/24 | 73 |

| Primary contactless crop | Scored | Median | Source-grid windows retained |
| --- | ---: | ---: | ---: |
| Raw | 2/12 | 30 | 3,089/3,105 |
| Lighting stack | 9/12 | 30 | 2,963/3,105 |
| Ridge-scale local contrast | 12/12 | 32 | 3,042/3,105 |

The current preservation code checks the **full fixed grid**, counting supported/faint source windows and retaining rejected windows as controls for new texture. The old contrast report sampled five source windows per crop. Its `60/60` and `1,214/1,215` counts must not be presented as current results. Even the raw crop can lose a faint source window under the stricter waveform pass rule.

Across all 243 held-out captures, retained-window counts are **101,774/102,080 raw**, **99,265/102,080 lighting**, and **100,374/102,080 local contrast**. These overlapping windows are not independent test subjects. Preservation means agreement with source texture; it does not prove a region is a fingerprint.

For the 18-window degradation study, raw and lighting both retain at least half the windows through ×0.25 downscaling, JPEG quality 10, bilateral smoothing σ=32 and unsharp amount 400%. These are the strongest tested levels, not universal limits. The small-window study and full-grid contrast study use different denominators.

## Evidence and reproduction

[Full-run reports](doc/benchmarks/2026-11-28/full/), [run metadata](doc/benchmarks/2026-11-28/full/run.json) and [checksums](doc/benchmarks/2026-11-28/full/sha256.json) preserve the exact reports, source hashes, input manifests, commands, image ID and timings. Earlier local runs remain in the ignored `results/` directory; the repository keeps the final run and Ubuntu verification records.

```bash
python3 scripts/reproduce.py --suite quick
python3 scripts/reproduce.py --suite full --download --update-docs --pdf
```

Each run writes a new output directory; a nonempty one is refused. Input conflicts, source/image mismatch and failed experiments stop the workflow. If development selects a contrast strength other than the frozen 40, holdout evaluation stops for review. `--update-docs` installs measured table fragments; `--pdf` also compiles the documentation using host `pdflatex` and checks its 1–5 page limit. `--step NAME` runs a selected stage; alignment requires the detection report from the same full run.

## Clean Ubuntu verification

A new **Ubuntu 24.04.5 LTS VM with actual KVM acceleration**, four vCPUs and 8 GiB RAM built the image from source using rootless Podman 4.9.3. Dependencies and models were downloaded in the guest; the demo photos were fetched there too. Scientific inputs were reused as a byte-verified cache, with no host packages, container image, model weights or response cache transferred.

All five quick steps passed and reproduced the host's controlled metrics; only latency differed. All 126 software tests and the full browser workflow passed: sixteen real loads/refreshes, stale assets, desktop/mobile bounds, automatic two-hand/ten-finger analysis, crop switching, JSON export and a real collection job. The collection result exactly equalled direct UI analysis and its source SHA-256. All 45 matching API scores equalled the experiment. Source archives work without `.git` or a Git executable. [Validation record](doc/benchmarks/2026-11-28/ubuntu-validation.json), [metric comparison](doc/benchmarks/2026-11-28/ubuntu-metric-parity.json). The VM was shut down after testing.

The initial 5 GiB VM could inspect photos but its collection ranker waited for the 3 GiB reserve. The complete collection check passed after allocating 8 GiB; README now states the requirement and the headless Podman logout setting.

<details>
<summary>Supporting optical reference comparison</summary>

The supporting experiment uses **SourceAFIS 3.18.1**, through the same Java/Python adapter called by the selected-crop UI. This does not change detection, quality scores or photo review ranking. [Reports and frozen protocol](doc/benchmarks/2026-11-28/full/) include all trial scores and calibration. The full-run step took **53.19 seconds**.

The pilot uses 60 subjects, one right index finger each and four captures: 30 development / 15 validation / 15 test subjects. Debug subjects 90 and 91 stay in development. Validation and test each enrol 10 people using capture 1, reserve 5 people as unknown, and probe with captures 2–4. The threshold is at least 40 and above all observed validation impostor scores; the maximum was 18.95, so the frozen value remains **40**.

| Optical test condition | Correct known probes / 30 | Unknown accepts / 15 |
| --- | ---: | ---: |
| Clean captures | 30 | 0 |
| Resolution ×0.5 / ×0.25 / ×0.125 / ×0.0625 | 30 / 19 / 0 / 0 | 0 / 0 / 0 / 0 |
| Blur σ=0.5 / 1 / 2 / 4 px | 30 / 30 / 24 / 0 | 0 / 0 / 0 / 0 |
| JPEG quality 90 / 70 / 45 / 20 | 30 / 30 / 30 / 30 | 0 / 0 / 0 / 0 |
| Box smoothing radius 1 / 2 / 4 / 8 | 30 / 30 / 0 / 0 | 0 / 0 / 0 / 0 |
| Unsharp amount 50 / 100 / 150 / 200% | 30 / 30 / 30 / 30 | 0 / 0 / 0 / 0 |

Clean rank-1 retrieval was 30/30. There were zero false accepts among 420 completed clean impostor comparisons. These are repeated captures of only 15 test people; they do not establish a rare false-match rate. Extraction failures remain failures in the known-probe denominator. Downsampling and restoration to the original grid preserve the declared physical scale while removing detail. The same source crop and DPI produce exactly the same score through the app API as in the benchmark.

Subject sets do not overlap within this matching experiment. The data appeared in earlier quality studies, so it is not a new independent final test of the whole project. Ordinary/partial photo comparisons remain diagnostic, with an inconclusive verdict; there is no calibrated contactless-to-scan or wild-photo identification result.

```bash
python3 scripts/reproduce.py --suite full --step matching --output results/reference-matching
```

The same fixed threshold was confirmed on 15 additional, previously unused people: **30/30 correct enrolled probes and 0/15 unknown accepts**. Quarter resolution retained 15/30, eighth resolution 0/30; blur sigma 2 retained 26/30 and sigma 4 retained none. Some JPEG and sharpening settings lost matches in this cohort. All 20 degraded conditions had zero unknown accepts. [Confirmation report](doc/benchmarks/2026-11-28/full/matching-confirmation.json); [frozen policy](scripts/data/matching-confirmation-policy.json). No parameter was retuned.

</details>

## The exploratory photo bank is separate

The bank run used the actual UI, including all rotations, searchable fingers and crop/enhancement selection. At its agreed cutoff it had 9,308 complete UI results and 79 photos with numeric scores. The recorded visual review classified these as 10 promising, 3 uncertain and 66 wrong-region/material selections. The student approved the ten [Showcase](http://127.0.0.1:8000/?dataset=showcase) positives.

The short suites do **not** rerun that bank or automatically regenerate visual judgements. [Photo and crop decisions](doc/candidate-review.md) remain versioned; original bank reports and backups remain local. Unscored/deferred photos were not reviewed, so useful-photo recall is unknown. Source hashes and crop coordinates let those decisions be checked against the archived results.

These benchmarks measure detection, crop quality, texture preservation and scale assumptions. The separate optical pilot measures controlled matching; [its scope and limits](doc/reference-matching-plan.md) explain why wild-photo identification remains unvalidated.
