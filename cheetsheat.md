# BIO Scanner — quick map and next steps

Updated 2026-11-28. **Focus: help a person find photos worth examining for fingerprints.** Controlled reference matching is now available; wild-photo identity accuracy is unvalidated.

## What the long run actually found

- 35,394 distinct originals considered; 25,514 coarse reports completed, 1 screen error, 9,879 metadata exclusions.
- 9,308 full UI reports completed; 16 incomplete and 8,695 deferred at 17:00.
- 79 photos had a numeric NFIQ score. All 91 scored crops were visually checked with AI assistance.
- **10 promising photos, 3 uncertain, 66 wrong-region/material selections.** [See the list](doc/candidate-review.md).

These are review results, not identification accuracy. Unscored and deferred photos were not visually checked. Fabric, hair and wallpaper still fool the source and outline checks.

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
| Hand finding | Current controlled detection: 99.4%. Open Images: 47.8% recall, 73.0% precision. | Improve missed scene hands. |
| Palm/back and crops | Current palm/back accuracy: 97.6%; paired tip error 7.03 → 4.79 px on 113 tips. | Inspect wrong crops before changing the method. |
| Partial fingers | Recovery works, but false candidates remain. | Label recovered crops and count false alarms. |
| Source detail and scale | Patterned materials can receive numeric quality scores. | Check consistency across paths and validate the 5% cutoff. |
| Filters and crop search | Current 12-crop check: 2/12 raw → 12/12 contrast scores; 3,042/3,105 source-grid windows retained by contrast. This is texture agreement, not identity. | Measure speed and check more real photos. |
| Reference comparison | Optical pilot: 30/30 enrolled probes correct; 0/15 unknown accepts. Quarter resolution: 19/30; eighth resolution: 0/30. | Validate photo-to-scan separately; keep photo verdicts inconclusive. |
| Ranking and recommendations | Real UI used for 9,308 complete reports. Visual review: 10 promising / 3 uncertain / 66 rejected scored photos. | Get independent human labels; inspect unscored photos for misses. |

Current reruns and their scope: [benchmarks.md](benchmarks.md). Use `python3 scripts/reproduce.py --suite quick` or `--suite full`; `--update-docs --pdf` rebuilds the tables and documentation.

The complete 15-step reproduction passed in 44 minutes. [Current reports](doc/benchmarks/2026-11-28/full/) cover detection, controlled hands, tips, degradations and enhancement. A clean Ubuntu KVM build passed the quick suite and full browser workflow, including exact agreement between a collection result and direct UI analysis. The earlier [real-photo comparison](results/usefulness-20261126-215944/RESULTS.md) remains historical evidence.

## Plan of attack

1. **Fix wrong regions first.** Use the recorded fabric, hair, wallpaper, glove and nail mistakes. A high texture score must not be mistaken for a finger pad.
2. **Use Showcase for the demo.** The student approved its ten positives. Keep those examples separate from a new final test.
3. **Look for missed good photos.** Review an unscored/screen-rejected sample. The current list does not measure recall.
4. **Finish delivery.** Reproduction and clean Ubuntu checks are complete. The [small matching pilot](doc/reference-matching-plan.md) remains supporting work; wild photos are the main story. Prepare tomorrow's slides and package the submission. [Full audit](doc/assignment-audit.md).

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

Legacy analysis and dataset imports still work through `_compat.py`. The main photo CLI is `python -m bio_scanner`.

## Execution notes

Full ranking opens the actual UI in Chromium and exports its chosen result. The ordinary photo CLI only runs the base pipeline. A running UI server is required for the ranker.

The large run used six identical backend workers and 16 UI browser workers. MediaPipe hand/landmark detection used the RTX 4050; pose refinement, ridge checks, filters and NFIQ stayed on CPU. Shared caching preserved completed work. None of this validates an identification claim.
