# Benchmark results

These are measurements from this run, not unit-test counts.

Analysis uses the CPU image. Stage benchmarks share the scanner's backend functions;
they do not replace the full UI search or its photo-bank results.

| Step | Seconds | Report |
| --- | ---: | --- |
| 11k | 652.87 | [11k-hands-full.json](11k-hands-full.json) |
| detection | 452.3 | [benchmark.json](benchmark.json) |
| alignment | 143.52 | [alignment-benchmark.json](alignment-benchmark.json) |
| fingertips | 196.24 | [fingertip-benchmark.json](fingertip-benchmark.json) |
| nfiq | 86.75 | [nfiq2-audit.json](nfiq2-audit.json) |
| enhancement | 24.12 | [enhancement-audit.json](enhancement-audit.json) |
| contrast-development | 177.55 | [contrast-development.json](contrast-development.json) |
| contrast-holdout | 38.22 | [contrast-holdout.json](contrast-holdout.json) |
| contrast-captures | 327.08 | [contrast-holdout-all.json](contrast-holdout-all.json) |
| scale | 4.94 | [contrast-scale-check.json](contrast-scale-check.json) |
| lighting | 49.11 | [lighting-audit.json](lighting-audit.json) |
| light-direction | 276.23 | [light-direction-audit.json](light-direction-audit.json) |
| hagrid | 114.81 | [hagrid-v2-audit.json](hagrid-v2-audit.json) |
| matching | 53.19 | [matching.json](matching.json) |
| confirmation | 47.62 | [matching-confirmation.json](matching-confirmation.json) |

Source hashes, dataset manifests, exact commands and image ID are in [run.json](run.json).

## Detection

| Dataset / split | Profile | Images | Precision | Recall |
| --- | --- | ---: | ---: | ---: |
| open-images / holdout | baseline | 116 | 0.9722 | 0.2811 |
| open-images / holdout | full-frame | 116 | 0.8958 | 0.3454 |
| open-images / holdout | balanced | 116 | 0.7301 | 0.4779 |
| hagrid / holdout | balanced | 1152 | 0.8378 | 0.9656 |

## NFIQ 2 on optical reference scans

| Condition | Scored / inputs | Median |
| --- | ---: | ---: |
| original | 24/24 | 70.5 |
| 2 px blur | 24/24 | 62.5 |
| 4 px blur | 0/24 | -- |
| half resolution | 24/24 | 73 |

## Controlled ridge survival

6 subjects, 18 fixed source windows. The working criterion is at least 50% retained windows.

| Degradation | Raw limit | Lighting-stack limit |
| --- | ---: | ---: |
| Gaussian blur (px) | 3 | 4 |
| Downscale factor | 0.25 | 0.25 |
| JPEG quality | 10 | 10 |
| Bilateral sigma | 32 | 32 |
| Unsharp amount | 400 | 400 |

## Frozen local-contrast setting on held-out subjects

| Method | Scored / crops | Median | Retained windows |
| --- | ---: | ---: | ---: |
| Unenhanced | 2/12 | 30 | 3089/3105 |
| Lighting stack | 9/12 | 30 | 2963/3105 |
| Ridge-scale local contrast | 12/12 | 32 | 3042/3105 |

## Scale check

15 optical subjects compared. Median absolute relative scale error: 22.8%.


## Development selection

Selected contrast RMS: 40 from 24, 40 and 56, using 38 development subjects.

| Setting | Mean usable score |
| --- | ---: |
| 24 | 31.23 |
| 40 | 31.67 |
| 56 | 30.87 |

## Repeated captures on held-out subjects

12 subjects; repeated captures are not independent people.

| Method | Scored / captures | Median | Retained windows |
| --- | ---: | ---: | ---: |
| Unenhanced | 78/243 | 46 | 101774/102080 |
| Lighting stack | 220/243 | 43 | 99265/102080 |
| Local contrast | 243/243 | 42 | 100374/102080 |

## Controlled reference matching

SourceAFIS 3.18.1; validation-selected threshold 40. Gallery: 10 enrolled test subjects; 5 unknown test subjects.

| Condition | Correct known-finger identifications | Unknown accepts |
| --- | ---: | ---: |
| Original | 30/30 | 0/15 |
| Resolution factor 0.5 | 30/30 | 0/15 |
| Resolution factor 0.25 | 19/30 | 0/15 |
| Resolution factor 0.125 | 0/30 | 0/15 |
| Resolution factor 0.0625 | 0/30 | 0/15 |
| Blur sigma (px) 0.5 | 30/30 | 0/15 |
| Blur sigma (px) 1 | 30/30 | 0/15 |
| Blur sigma (px) 2 | 24/30 | 0/15 |
| Blur sigma (px) 4 | 0/30 | 0/15 |
| JPEG quality 90 | 30/30 | 0/15 |
| JPEG quality 70 | 30/30 | 0/15 |
| JPEG quality 45 | 30/30 | 0/15 |
| JPEG quality 20 | 30/30 | 0/15 |
| Box smoothing radius 1 | 30/30 | 0/15 |
| Box smoothing radius 2 | 30/30 | 0/15 |
| Box smoothing radius 4 | 0/30 | 0/15 |
| Box smoothing radius 8 | 0/30 | 0/15 |
| Unsharp amount 50 | 30/30 | 0/15 |
| Unsharp amount 100 | 30/30 | 0/15 |
| Unsharp amount 150 | 30/30 | 0/15 |
| Unsharp amount 200 | 30/30 | 0/15 |

Repeated captures and degraded versions share subjects. This small optical pilot does not establish contactless or ordinary-photo identification accuracy. Pair errors, extraction coverage and the frozen subject protocol are in matching.json.

## Scope

Reference identification is evaluated only when the matching experiment is included. NFIQ measures quality,
and the ridge comparison measures preservation of the same source pattern.
The 28 November photo-bank scan and its visual review are separate archived evidence;
these short stage experiments do not rerun that scan or regenerate human review labels.
