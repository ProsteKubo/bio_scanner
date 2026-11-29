# Presentation cues

**6 minutes · 10 main slides · 4 hidden backups.** PowerPoint: click reveals. PDF: static.

| Slide | Time | Keywords |
|---|---|---|
| 1 · Fingerprint detail | 0:00–0:10 | Ordinary photos · recover detail · review order |
| 2 · Automatic analysis | 0:10–0:40 | **3 clicks** · pretrained localisation, briefly · every pad · 24 methods · eligibility · best score first |
| 3 · Enhancement gallery | 0:40–1:30 | **1 click** · six of 24 methods · NFIQ 2 / 100 · same real medal crop · lighting 46 · CLAHE 60 · FFT 54 · Gabor 60 · RAT 50 · local contrast selected 65 |
| 4 · Ridge detail / blur | 1:30–2:10 | **1 click** · actual crop under σ3 / σ4 blur · counts across 6 reference crops, 18 windows · original 18/18 → 14/18 → 1/18 |
| 5 · Enhancement coverage | 2:10–2:50 | **2 clicks** · counts = 12 held-out subjects · example = subject 20 · same crop · lighting → contrast · 38 dev → RMS 40 |
| 6 · False positives | 2:50–3:25 | **1 click** · forearm/sleeve 48 · sofa 46 · periodic texture can score · inspect original context |
| 7 · Photo bank | 3:25–4:10 | **3 clicks** · 9,308 completed → 79 scored → 10 promising · 91 crops reviewed · 3 uncertain / 66 rejected · full photo → pad: medal 65 / iPod 53 / family photo 34 |
| 8 · Live demo | 4:10–5:30 | Browser · medal best 65 · second fingertip · original/enhanced · current collection · rank button · originals unchanged |
| 9 · Deliverables | 5:30–6:00 | **3 clicks** · automatic best crop · source evidence · ranked review |
| 10 · Thank you for your attention | 6:00 onward | Audience questions · leave closing photo visible · backups 11–14 |

## Demo

Prepare [Showcase / medal](http://127.0.0.1:8000/?dataset=showcase&sample=24253cd29a433da1) before the talk.

- Best **65**, ridge-scale local contrast → another fingertip → source comparison.
- Medal: no full hand; recovered partial fingers.
- Dataset selector → current collection → **Analyze & rank**.
- Five-photo set: **Close-up hands** (`pad-audit`). Fresh ranking takes minutes; start beforehand. Saved older rankings may be marked stale.
- Return to slide 9. Offline fallback: slide 8 UI screenshots.

## Questions / hidden backups

**11 · Matching:** SourceAFIS 3.18.1 · threshold 40 · 30/15/15 dev/validation/test subjects · test: 10 enrolled + 5 unknown · capture 1 gallery; 2–4 probes · clean 30/30 known, 0/15 unknown · quarter-size 19/30; eighth-size 0/30 · whole optical prints; wild-photo identity inconclusive.

**12 · Settings:** pretrained weights · no local training · Balanced dev F1 65.7% vs 58.9% · sharpness cutoff 12 · RMS 24/40/56 on 38 dev → 40 → 12 held-out · robustness 60 × 21 conditions.

**13 · Detector metrics:** Open Images holdout · 116 photos / 249 labelled hands · 119 found / 130 missed · 44 extra boxes · box IoU ≥ 0.5 · shared detector stage.

**14 · Palm-gate chart:** 60 held-out hand photos · Gaussian blur · hand detection remains high · gate pass 48/60 clean, 5/60 at σ1, 0/60 at σ2 and σ4.

**NFIQ 2:** experimental photo quality score · contact-scan calibration at 500 PPI.

**Source check:** repetition · spacing · direction · band correlation ≥ 0.6 · multiple window sizes · fabric can pass too.

**Bank scope:** 35,394 distinct originals considered · 9,879 metadata exclusions · cutoff left some deferred · reviewed shortlist, no whole-bank recall estimate.

## Sources

Official [FIT VUT template](https://www.fit.vut.cz/study/theses/Sablona_prezentace_pptx_2022.zip), 16:9. Results: `../doc/benchmarks/2026-11-28/full/`; review: `../doc/candidate-review.md` and `../doc/candidate-review-crops.csv`.

Authors: **Jakub Kapitulčín · Prokop Schield**.

Images: Pexels `2126879`, closing `8058965`; controlled `contactless-20_10_1`; review crops `013`, `018`, `001`, `005`, `062`; medal `24253cd29a433da1`. Actual gallery outputs from the medal UI; blur images from benchmark `contactless/1/raw/1_2_1_0.jpg`. Current UI captures: 29 November 2026.

Slide 7: full originals with the selected source region outlined; crops below. Family photo: supporting adult finger.
