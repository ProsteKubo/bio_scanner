# BIO Scanner — quick map and next steps

Updated 2026-11-27. **Focus: help a person find photos worth examining for fingerprints.** Matching and identity lookup are postponed.

## What we are building

An examiner has photos from an unlocked notebook or phone. They choose a collection, press a button, then inspect the most promising photos first. We save an ordered list and links; originals stay in place. Single-photo analysis remains the core.

On the website, choose a **dataset and filter**, then open **Rank a collection**. Choose a photo count and start manually. The default is **all photos in the currently selected dataset and filter**; a smaller subset is an explicit choice. The five close-up photos are one collection, not a separate mode. Every dataset in the picker can be ranked, including detection-only sets and reference crops.

## How a photo is analyzed

1. **Read it.** Apply camera rotation and keep coordinates tied to the original.
2. **Find hands.** MediaPipe scans the whole photo at 0°, 90°, 180° and 270°, including smaller image sections. Merge repeated detections and keep source coordinates.
3. **Find pads.** Estimate palm/back, follow fingertip outlines, and refine landmarks with RTMPose. A separate search recovers some partial fingers.
4. **Check source detail.** Look for repeated lines at several sizes and directions in the original pixels. Check size, bending, overlap and clipping. Patterned objects can still cause false alarms.
5. **Measure quality.** Use a measured scale when available; hand landmarks give a rough fallback. NFIQ 2 scores ordinary photos experimentally.
6. **Find the best tested result automatically.** Search crops and rotations for every searchable finger on every hand, including recovered and estimated pads. Run the enhancement comparison on each chosen crop. Prefer supported source detail, then the highest score from processing that preserves it. Open that result and keep the other completed results available to click through.

Current settings: 24 px minimum pad side, 96×96 exported fingerprint, roughly 3–24 px line spacing, and 0.3–0.8 mm spacing when physical scale is available. These are working settings to evaluate.

## What the results mean

**Current photo**, visible under **Pipeline results**, shows the photo just analyzed. It includes the whole-photo assessment and, after inspection, the selected crop’s assessment. Selecting another crop opens its cached best result. **Show best found** returns to the automatic choice. Manual selections remain selected while background work finishes. Original crop stages remain available in a closed comparison.

| Review group | Meaning |
| --- | --- |
| **Review first** | A plausible pad has repeated source detail and a quality score. |
| **Possible detail** | Detail looks promising, but scoring, outline or scale is uncertain. |
| **Weak candidate** | A candidate exists, but convincing source detail is missing. |
| **Nothing found** | No candidate found; a missed detection is still possible. |
| **Could not analyze** | Analysis failed. Keep this separate from finding nothing. |

Sort by **review group → quality score → source detail**. Automatic photo selection now uses those same outline, size, pose and clipping checks; an estimated pad cannot outrank a checked, source-supported scored pad. Promising unscored crops stay ahead of weak scored crops. The current source-detail cutoff is 5%; it still needs human validation. Processed scores affect ranking only when the full source-window check passes: enough original detail must remain, and retained source area must outweigh both lost source area and unmatched output texture. Partly verified results show their limits. The existing 5% source-support cutoff remains an unvalidated working rule. Manual selections keep an unverified-outline warning.

`review.csv`, `ranking.json` and `review/` links contain the review order. Previous score-only outputs remain available.

Unsearchable candidates and failed searches are reported separately. “Best” means best among the tested candidates and source-preserving methods, not proof that a fingerprint is identifiable.

Latest [source-pattern audit](results/pattern-authenticity-audit/RESULTS.md): the reported FFT score of 38 came from a crop with only 0.74% mapped source support. It is now diagnostic only. The earlier automatic FFT score of 39 also fails the broader source check; it is not validated fingerprint detail.

## Evidence and remaining work

No completion percentages: implemented features can still give poor results.

| Part | Observed evidence | Next step |
| --- | --- | --- |
| Reading and coordinates | Before/after photo checks preserve crop coordinates and pixels. | Protect existing behavior. |
| Hand finding | Historical reports: 98.8% on controlled hands; 46.6% recall on scene hands. | Improve missed scene hands. |
| Palm/back and crops | Historical reports: 97.2% palm/back accuracy; tip error 6.30 → 3.94 px. | Inspect wrong crops before changing the method. |
| Partial fingers | Recovery works, but false candidates remain. | Label recovered crops and count false alarms. |
| Source detail and scale | Patterned materials can receive numeric quality scores. | Check consistency across paths and validate the 5% cutoff. |
| Filters and crop search | Historical 12-crop experiment: 2/12 raw → 12/12 contrast scores; 60 selected patches matched. That did not establish whole-crop preservation. | Measure speed and check more real photos. |
| Ranking and recommendations | Five real demo photos have saved outputs. | Human ranking labels are still missing; usefulness is not yet validated. |

Historical measurements: [detection](results/benchmark.json), [controlled hands](results/11k-hands-full.json), [tips](results/fingertip-benchmark.json), [contrast](results/contrast-holdout.json). These do not measure every later change. The [real-photo comparison](results/usefulness-20261126-215944/RESULTS.md) records the earlier analysis and ranking outputs.

## Plan of attack

1. **Label real outputs.** Mark each photo useful / uncertain / not useful, checking its original and crop. Include blur, missed fingers, overlap and patterned objects.
2. **Test ranking against those labels.** Count useful photos in the first 5 or 10, missed useful photos, false alarms and review time. Tune on one set and check on another.
3. **Fix the stage causing mistakes.** Prioritize wrong crops, missing source detail and bad review positions. Preserve pixels and coordinates during changes.
4. **Speed up useful work.** Measure time per stage, reuse measurements and limit searches that add no useful result.

NFIQ 2 assesses quality of fingerprint inputs; it does not certify that a photo pattern is a fingerprint. Rejected method scores stay visible as diagnostics.

Browser and unit tests check behavior. The [UI repair checks](results/dynamic-review-fix/RESULTS.md) cover real photo and crop changes, collection controls and error states. Human inspection of real outputs decides whether the analysis is useful.

## Code map

Under `src/bio_scanner/`:

| Folder | What lives there |
| --- | --- |
| `core/` | Photo pipeline, hand detection, landmarks and crops. Start with `pipeline.py`. |
| `quality/` | Source-detail checks, scale, NFIQ, filters and crop search. |
| `datasets/` | Dataset indexes, downloads and model setup. |
| `evaluation/` | Offline measurements and comparison reports. |
| `app/` | Web API, collection jobs and ranking CLI; browser files in `static/`. |

Old flat imports and commands still work through `_compat.py`. The main photo CLI is `python -m bio_scanner`.
