# Scored-photo visual review - 28 November 2026

The finished run produced **9,308 complete UI reports**. Only **79 photos** had an accepted numeric NFIQ 2 result. I checked all **91 scored crop results** from those photos against their original image context.

**Result: 10 promising photos, 3 uncertain photos, and 66 rejected selected regions.** The promising photos show plausible friction-ridge detail on a real finger pad. This is an AI-assisted visual review, not an expert fingerprint examination, a matching result, or proof of identification. A student should confirm these labels. They do not change the program's crop-export eligibility.

Scores below are the saved UI scores, not new measurements. Original photos and analysis records were not edited. The crop links show the unenhanced source pixels; the method column identifies the scored processing variant.

## Promising photos

| NFIQ 2 | Photo / original | Dataset | Selected crop | Scored method | What is visible |
| ---: | --- | --- | --- | --- | --- |
| 65 | [24253cd29a433da1.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-native/images/24253cd29a433da1.jpg) | open-images-native | [001](../results/ui-parity-restart/visual-review-20261128/crops/001-source.png) | Ridge-scale local contrast | Clear friction-ridge whorl on the exposed finger pad next to the medal. |
| 56 | [15459b85db3da07f.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-native/images/15459b85db3da07f.jpg) | open-images-native | [004](../results/ui-parity-restart/visual-review-20261128/crops/004-source.png) | FFT ridge-frequency band-pass | Curved friction ridges are visible on a thumb pad, although its automatic outline was unconfirmed. |
| 53 | [0cfadce7e884128f.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/0cfadce7e884128f.jpg) | open-images-closeup | [005](../results/ui-parity-restart/visual-review-20261128/crops/005-source.png) | Ridge-scale local contrast | Clear fine friction ridges on a finger pad beside a phone edge. |
| 48 | [pexels-2126879.jpg](/home/jakito/Downloads/School/BIO/proj/data/pad-audit/images/pexels-2126879.jpg) | pad-audit | [014](../results/ui-parity-restart/visual-review-20261128/crops/014-source.png) | FFT ridge-frequency band-pass | Visible ridge flow on an exposed finger pad in the dark-background palm photo. |
| 41 | [pexels-8058965.jpg](/home/jakito/Downloads/School/BIO/proj/data/pad-audit/images/pexels-8058965.jpg) | pad-audit | [031](../results/ui-parity-restart/visual-review-20261128/crops/031-source.png) | Sharpen before ridge-scale contrast | Friction-ridge detail is visible on a real pad in the monochrome palm close-up. |
| 36 | [be385620-6603-450d-bd2b-49feeccfadee.jpg](/home/jakito/Downloads/School/BIO/proj/data/hagrid-v2/images/four/be385620-6603-450d-bd2b-49feeccfadee.jpg) | hagrid-v2 | [050](../results/ui-parity-restart/visual-review-20261128/crops/050-source.png) | CLAHE · strong | Curved ridge detail is visible on the raised index pad; small crop and low source support warrant human confirmation. |
| 34 | [2a7b236382dc14fe.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/2a7b236382dc14fe.jpg) | open-images-closeup | [062](../results/ui-parity-restart/visual-review-20261128/crops/062-source.png) | Hong-style paired-phase mask · prototype | Clear friction ridges on the supporting adult finger. The full photo also shows a foot, but the selected crop is the adult finger pad. |
| 31 | [761faff1d3c25d6b.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/761faff1d3c25d6b.jpg) | open-images-closeup | [070](../results/ui-parity-restart/visual-review-20261128/crops/070-source.png) | Top-hat / black-hat | Fine ridge flow is visible on a real pad photographed against a leaf. |
| 29 | [68b5e7af876a3062.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/68b5e7af876a3062.jpg) | open-images-closeup | [082](../results/ui-parity-restart/visual-review-20261128/crops/082-source.png) | RAT regional binarization | Visible friction-ridge flow on a finger pad holding a phone. |
| 23 | [701f228e7772487f.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/701f228e7772487f.jpg) | open-images-closeup | [090](../results/ui-parity-restart/visual-review-20261128/crops/090-source.png) | Unenhanced | Fine ridge flow is visible on the real pad holding the phone; phone edge remains at the crop boundary. |

The best demonstration is `24253cd29a433da1`: the exposed pad next to the medal has a visible whorl and scored **65** with local contrast. Other fingers in the same photo scored 53 and 27. The engraved medal remains a useful negative control. The two Pexels palm photos and the clearly visible pads in the other listed photographs provide separate examples.

## Uncertain photos

| NFIQ 2 | Photo / original | Crop | Why it is uncertain |
| ---: | --- | --- | --- |
| 39 | [ace46adf-6c39-4572-b7a8-93a7e6ceef2f.jpg](/home/jakito/Downloads/School/BIO/proj/data/hagrid-v2/images/thumb_index/ace46adf-6c39-4572-b7a8-93a7e6ceef2f.jpg) | 036 | A real thumb pad is present, but ridges are too faint to confirm; dense fabric enters the upper crop. |
| 38 | [9219b016-adf5-4843-a21a-bfa32506973c.jpg](/home/jakito/Downloads/School/BIO/proj/data/hagrid-v2/images/one/9219b016-adf5-4843-a21a-bfa32506973c.jpg) | 040 | Palmar/thenar skin and large creases rather than a fingertip; clear friction-ridge detail is not resolved. |
| 37 | [95f8d4aec3da2a72.jpg](/home/jakito/Downloads/School/BIO/proj/data/open-images-closeup/images/95f8d4aec3da2a72.jpg) | 049 | A real pad is present but blurred; the crop includes a dense patterned knife handle that can supply false texture. |

## False positives and full list

The rejected crops include sofa upholstery, hair, printed shirts, wallpaper, wood grain, a face/hat/mask, gloves, nails and dorsal hand regions. Some were labelled as a checked outline by the program. The current geometry and source-pattern checks therefore do not establish that the region is a finger pad.

- [All 79 photos and their decisions](candidate-review-photos.csv).
- [All 91 crop decisions, source hashes and reasons](candidate-review-crops.csv).
- [Review sheets](../results/ui-parity-restart/visual-review-20261128/sheets/).
- [Machine-readable review summary](candidate-review-summary.json).

These labels describe the selected scored regions. A rejected scored region does not prove that no usable finger exists elsewhere in that photograph. The 9,229 complete reports without a numeric score were not visually reviewed; their false-negative rate is unknown. The bank screen also left 8,695 full analyses deferred and 16 incomplete at cutoff.

The 10 promising photos are a reviewed shortlist from a selected, partially analysed bank. **10/9,308 is not a detection recall or an estimate of how often ordinary photos reveal fingerprints.** The new review also overlaps development/held-out datasets and is not an independent test split.

## Assignment note

The assignment prohibits putting biometric data into an LLM and states no public-dataset exception. This visual audit was performed with an AI assistant at the user's explicit request; it must not be described as human-only or as having sent no images to an LLM. Resolve this point with the supervisor and have the shortlist checked independently.
