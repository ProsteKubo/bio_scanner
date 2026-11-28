# Reference matching: implementation, experiment and limits

**Implemented:** SourceAFIS 3.18.1, a local Java adapter, a controlled optical matching study, and reference comparison from the existing selected-crop panel. Photo detection, crop search, NFIQ and collection review order retain their original roles.

## How it fits the scanner

The existing pipeline finds a crop. **Compare selected crop with references** uses its unenhanced source pixels, orientation and scale. SourceAFIS extracts minutiae and compares them with cached gallery templates. The response contains the top reference IDs, raw similarity scores, threshold, scale provenance and candidate/inconclusive verdict. Matching is separate from NFIQ quality and does not change the automatic photo winner or collection order. JSON download includes the selected crop's comparison.

For whole optical samples, use **Controlled captures → Reference matching pilot**, select an enrolled probe, press **Score optical reference**, then compare. A known reference is another capture of the same labelled finger, never the query itself. The service excludes both identical files and lossless re-encodings with identical decoded pixels.

## Frozen controlled protocol

The pilot uses the optical scans already extracted locally: **60 people, one right index finger each, four labelled captures per person**. It checks source hashes and excludes duplicate captures. A decoded-pixel audit found no duplicate images among these 240 selected scans. Four duplicated capture pairs found elsewhere in the wider optical subset are not part of this pilot.

Subject partitioning is fixed before the experiment: **30 development, 15 validation, 15 test**. Adapter smoke-check subjects 90 and 91 are explicitly assigned to development. Remaining subjects are shuffled with seed 41. For validation and test, 10 people are enrolled and 5 are unknown. Capture 1 enrols each known finger; captures 2–4 are probes. Unknown people's images never enter the gallery. Thus each of validation and test has 30 known probes and 15 unknown probes.

The threshold is at least 40 and strictly above the largest validation impostor score, including unknown-person gallery comparisons. Validation's maximum impostor score was 18.95, so the frozen threshold is **40**. Test outcomes do not choose that threshold. No matcher is trained locally. See `matching-protocol.json`, `matching-calibration.json` and the exact pair scores in the experiment output.

**Evaluation limit:** these subjects have appeared in earlier project quality studies. This is a disjoint matching pilot with its own validation/test protocol, not an untouched final evaluation of every earlier project decision.

## Measured results

| Test condition | Correct enrolled identification | Unknown people accepted |
| --- | ---: | ---: |
| Clean independent captures | 30/30 | 0/15 |
| Half resolution | 30/30 | 0/15 |
| Quarter resolution | 19/30 | 0/15 |
| Eighth resolution | 0/30 | 0/15 |
| Gaussian blur σ=2 px | 24/30 | 0/15 |
| Gaussian blur σ=4 px | 0/30 | 0/15 |
| Box smoothing radius 2 | 30/30 | 0/15 |
| Box smoothing radius 4 | 0/30 | 0/15 |

Clean rank-1 retrieval was 30/30. There were no false accepts among 420 completed clean impostor comparisons, and no incorrect accepted identities. That is a small experiment with repeated captures of only 15 test people; it does not establish a rare false-match rate. Failed feature extraction counts as failure for known probes. The report separately records extraction coverage and completed comparison counts.

All four JPEG qualities (90/70/45/20) and unsharp amounts (50/100/150/200%) retained 30/30 correct identifications. Downsampling is followed by resizing to the original comparison grid so physical scale stays fixed while detail is removed. This avoids confusing scale mismatch with loss of fingerprint information. Other degradations reuse the existing benchmark filters.

The working boundary is at least 50% correct known-finger identification at the frozen threshold. Resolution crosses that boundary between ×0.25 and ×0.125; tested Gaussian blur crosses between σ=2 and 4 px. No interpolation or universal threshold is claimed.

**Additional frozen confirmation:** subjects 51–65 were absent from the earlier quality and matching cohorts. With the same threshold 40, ten enrolled fingers and five unknown people, clean probes again gave **30/30 correct, 0/15 unknown accepts**. Quarter resolution gave 15/30, eighth resolution 0/30; blur σ=2 gave 26/30 and σ=4 gave 0/30. Some JPEG, smoothing and sharpening settings lost matches in this cohort, so the original pilot's perfect results for those filters are not universal. All 20 degraded conditions had zero unknown accepts. The predeclared policy is in `scripts/data/matching-confirmation-policy.json`; no parameter was retuned after these results.

## Photo comparisons remain diagnostic

SourceAFIS needs image DPI supplied explicitly. Scans use sensor metadata; photos can use a measured reference line or the existing nominal ridge-spacing scale. The latter has 22.8% median error in our optical scale check. A partial crop or a photographic capture also changes the domain from the whole optical scans used in calibration.

The app therefore returns **inconclusive** for ordinary/partial photo crops even if their diagnostic score exceeds the optical threshold. A low score does not prove a finger is unusable or that its owner is absent. Whole optical probes can return **reference candidate above threshold**, with the candidate still subject to human review. No minutiae produces **insufficient material**.

The ten Showcase photos have no matching reference captures. We cannot evaluate genuine wild-photo identification on them. A future contactless-to-scan study needs verified independent paired captures, calibrated scale, and its own validation of gallery-level rejection. Palms would require a separate matcher and evaluation; SourceAFIS compares fingerprints.

## Reproduce

```bash
python3 scripts/prepare_data.py --profile quick
python3 scripts/reproduce.py --suite full --step matching --output results/reference-matching
```

The final matching step took 53 seconds here. It creates the report, frozen subject protocol, calibration, all comparison scores, template cache and `reference-gallery.json`. Existing reports are not overwritten. Restart the app after generating the default gallery, or set `BIO_SCANNER_REFERENCE_GALLERY` to another generated gallery path inside the container. Changing gallery size requires recalibration.

Sources: [SourceAFIS input, DPI and matching API](https://sourceafis.machinezoo.com/java), [SourceAFIS algorithm](https://sourceafis.machinezoo.com/algorithm), [Hu/Zhou capture labels and dataset](https://doi.org/10.5061/dryad.612jm649q).
