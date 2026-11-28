# BIO Scanner

FIT VUT project on how much palm and fingertip information survives in ordinary photographs. See the [assignment and grading criteria](assignment.md) and the plain-language [project map and improvement plan](cheetsheat.md). The current focus is sorting photos for human fingerprint review; reference matching and identity lookup are postponed.

## Current real-photo results (28 November 2026)

The overnight search considered **35,394 distinct originals**. The coarse API screen completed on **25,514** photos, with one decode/request error; **9,879** were excluded by existing dataset/hand-side metadata. The screen checks hand/pad geometry, without ridge scoring. It passed 18,005 photos; earlier candidate filenames were also rechecked from scratch in the real UI.

At the agreed 17:00 cutoff there were **9,308 complete UI reports**, **16 incomplete analyses** and **8,695 deferred full analyses**. Of the complete reports, **79 photos** had a numeric NFIQ 2 result. The other 9,229 did not. These totals do not mean that every photo received the full search.

An AI-assisted visual check covered all **91 scored crop results** in those 79 photos: **10 photos have promising visible finger-pad ridges, 3 remain uncertain, and 66 selected the wrong region/material**. Upholstery, hair, wallpaper, printed clothing, gloves, wood grain and nails can pass the current checks. The best reviewed source-pad example scored 65; that score does not establish identification.

- [The 10-photo shortlist, uncertain cases and review limits](doc/candidate-review.md).
- [All 79 photo decisions](doc/candidate-review-photos.csv) and [all 91 crop decisions](doc/candidate-review-crops.csv).
- [Assignment audit and unfinished requirements](doc/assignment-audit.md).

Select **Showcase** in the photo picker, or open [Showcase](http://127.0.0.1:8000/?dataset=showcase), for the ten reviewed positives. This collection references the originals in their existing datasets; no images are copied. Its **Analyze & rank** button uses those ten photos. The collection definition is versioned in `src/bio_scanner/datasets/showcase.json`; only locally available originals are listed.

The large bank is exploratory and overlaps earlier development/held-out datasets. Visual labels need independent student confirmation. Unscored, screen-rejected and deferred photos were not visually reviewed, so useful-photo recall and identification accuracy are unknown. The historical stage experiments below retain their original denominators and are not new measurements of the changed automatic search.

## Run the local inspector

```bash
podman build -t bio-scanner .
podman run --rm --name bio-scanner-review -p 127.0.0.1:8000:8000 \
  -v "$PWD/data:/app/data:ro" -v "$PWD/results:/app/results:ro" bio-scanner
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The app opens the provided gesture photo when `data/smoke/` is mounted. Choose a dataset image or upload a JPEG, PNG or WebP. The main page offers photos taken in the wild. Its picker also has two separate groups. **Hand detection only** holds COCO-WholeBody, which shows hand finding but has no photo with a visible fingerprint, so the automatic fingertip analysis is skipped there. **Assignment degradation tests** holds the generated 11k Hands degradations the assignment requires. Out-of-focus Open Images and HaGRID photos are the more informative test of real blur. [Controlled captures](http://127.0.0.1:8000/controlled) is a separate page for the contactless fingerprint references and lighting comparisons. Those were captured for fingerprint work, so they only show whether the scanner finds fingerprints at all on good photos. The default scans the whole photo. Use **Select area** and **Analyze area** to re-run on part of the original image. Switch profiles to see what changes. The overlay distinguishes annotated and predicted boxes and highlights annotated hands missed in the benchmark.

The **Fingertip crops** panel groups named fingers from the selected hand and recovered candidates for review. Select a card to see the crop and use **Show in original photo** to find its source. An exportable card shows the exact fingerprint PNG with the hand and finger name. Other cards show a review crop or a landmark estimate. Solid markers indicate a supported contour and dashed markers indicate a landmark estimate. The **Raw landmarks** overlay lets you compare against the initial MediaPipe skeleton. Download JSON for the screening reasons and source coordinates. Image and crop summaries include pixel counts. For a measured scale, use **Calibrate scale**: draw across a visible reference of known length and enter its millimeter measurement. This image-local calibration may be inaccurate at other depths or under perspective distortion.

When a hand detection provides usable 3D landmarks, the scanner also estimates pixels/mm from its projected hand-bone lengths and MediaPipe world landmarks, which are reported in meters in the [Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker). This per-hand fallback is explicitly labeled **uncalibrated**; the reported bone-pair spread describes internal consistency, not physical accuracy. It is an estimate, not a substitute for a known reference. If only a partial-finger candidate is available and no reference was provided, physical units remain unavailable rather than being inferred from an assumed finger size. The aligned-crop diagram maps the actual source crop outline through its affine transform to the upright result. Uploads can be up to 128 MiB and 64 megapixels. Files over 8 MiB are buffered in temporary local storage during the request.

**Analyze texture** lets you draw directly on any source photo, even when hand detection fails. The manual rectangle stays selected when crop search finishes. Choose **Use best crop** to switch. If the detector finds finger landmarks but cannot separate the pads, select a finger card and use **Analyze texture at estimated index/middle** to inspect the proposed pixels. When a selected area falls within a detected hand, its landmark scale is offered for exploratory NFIQ scoring; a reference-line calibration takes precedence. These selections can include a neighboring finger.

Balanced detection retries overlapping tiles and four half-frame views after the original-frame pass. If these all miss, it checks four overlapping, focused central crops at 0.10 detection and presence confidence, then retries the full frame. At that confidence the model can stack all four finger chains on one digit; such a relaxed skeleton is discarded when the same joint of the middle two finger levels spans under a quarter of the wrist-to-middle-knuckle length. Among 4,444 hands found by either pass in the local photos, the 1st percentile is 0.56; the discarded skeletons sat on a single fingertip or thumb. Any recovered result is still subject to the normal hand and fingertip screening. For outlined fingers with plausible geometry and no measured scale or usable ridge spacing, NFIQ scoring and crop search can use the owning hand's MediaPipe scale estimate. Landmark-scale scores are exploratory and shown explicitly. A score supported by measured ridge spacing takes precedence over a landmark-scale trial. Fingerprint export continues to use the source-evidence checks.

### Crop stages and rotation retry

Each fingertip uses the distal joint-to-tip axis and measured image contours. MediaPipe supplies hand detection, handedness and 3D geometry. A local [OpenMMLab RTMPose-Hand5](https://github.com/open-mmlab/mmpose/blob/main/docs/en/user_guides/inference.md) pass refines landmarks on a rotated hand crop. The scanner checks both proposed distal segments for side edges and tip boundary evidence before selecting a crop. To proceed to fingerprint normalization, a fingertip still needs a sufficiently frontal palmar view, no nearby overlapping tip, at least 24 × 24 source pixels in the pad, and repeated directional texture at source scale. The texture check combines band energy and repetition across the candidate ridge direction. These criteria screen candidates for later scoring.

A located tip can show its source and aligned crops even when fingerprint normalization is blocked. The crops extend the measured width and height by 20% around the same center. Screening still uses the original inner area, so the extra border cannot provide ridge evidence. **Compare sharpening** shows the same aligned crop before and after a mild unsharp mask. The thumb uses a stricter palmar orientation and texture check. An eligible fingertip also has a downloadable 96 × 96 grayscale PNG whose alpha channel marks valid pixels. The JSON gives the crop, rotation and affine mappings to source coordinates. The wrist-to-middle-knuckle axis supports the separate hand-surface diagnostic.

**Analyze texture** works on uploads and dataset photos. Draw a rectangle or open an extracted fingertip or palm. **Image comparison** opens the original color crop next to the lighting stack. The step selector gives exposure and shading alone, the stack with local contrast, optional sharpening, and the individual controls. **Crop geometry** gives the aligned crop and the normalized crop when available. The image transformations are previews. The spectral measurement uses native luminance pixels inside the original inner region, before alignment, resizing or enhancement. The overview is scaled for crops larger than 768 px on a side. Selected analysis windows always display the original sampled pixels.

**Spectral quality** links each numbered source window to five cross-ridge transects, the center line's gray levels, its fitted wave, the average directional spectrum and the 2D Fourier peak pair. A frequency of 0.2 cycles per source pixel means a repeat every five source pixels. The method removes a linear lighting trend and uses a Hann taper. It searches 24, 30, 36, 52, 76 and 112 px windows for periods from about 3.1 to 24 px. Each size searches only frequencies it can resolve, with at least 3.2 cycles per window. A window needs a directional peak with appreciable contrast and at least three of five parallel transects showing repeat and alternation. Nearby windows at another size corroborate the pattern when the direction is within 25° and the frequency ratio is between 0.8 and 1.25. This uses the cross-ridge signature idea described by NIST. [NIST IR 8382, §4.5](https://nvlpubs.nist.gov/nistpubs/ir/2021/NIST.IR.8382.pdf)

**Area with support** maps the union of the central halves of the smaller agreeing windows. The area overlay uses an additional center check to reduce contributions from texture near window edges. This area is an estimate of where the algorithm found repetition. It is influenced by window size, curvature and sampling near crop boundaries. Fabric and engraved details can also have periodic texture. The readout lists the range of local spacings so the strongest window can be interpreted in context.

Draw a reference line on an object of known length in the region's plane to get px/mm. Dividing spacing by px/mm gives mm per ridge and multiplying frequency by px/mm gives cycles/mm. The interface also labels the weaker scale estimated by MediaPipe from landmarks. Without a scale, results stay in source pixels.

With a scale, each result includes `ridge_band`: the physical ridge spacing of 0.3 to 0.8 mm converted to source pixels, the share of that band that lies inside the searched periods, the pixels per typical 0.45 mm ridge, and the sampling limit. A sampled pattern needs at least two pixels per period, so the smallest resolvable spacing is 2 / (px/mm) mm. With a reference-line scale, a window whose measured spacing lies outside that band loses its support. The measurement itself is unchanged, so the band can remove support and never add it. A region whose band falls entirely outside the searched periods therefore stays unconfirmed, and with the 3.1 px minimum period the band is fully searchable only above about 10.3 px/mm. A landmark estimate is too uncertain to exclude a pattern by its spacing, so it adds the report and rejects nothing.

Run `PYTHONPATH=src python -m bio_scanner.texture_audit` to compare paired native crops and 4 px Gaussian blur. The audit includes phone fingerphotos, controlled contactless captures, optical scans and in-scene controls. The web report is under **Partial texture checks**. To reproduce the exposed-pad check, open the [medal sample](http://127.0.0.1:8000/?dataset=open-images-native&sample=24253cd29a433da1). In its 2000 × 1328 original, draw a rectangle from about 75.5–80.6% across and 70–77.3% down.

In this audit, the exposed pad had 66.5% supported area and a median spacing of 7.27 source px. The metal and fabric controls had 3.0% and 1.2% supported area. Across 24 contactless reference crops, median supported area fell from 26.1% to 1.8% after blur. In the four phone fingerphotos the median instead rose from 10.1% to 17.8%, while median band contrast fell from 11.84 to 3.90 gray levels. Blur can leave coarse periodic structures, so report area together with spacing and contrast.

### Lighting and image enhancement

The lighting stack estimates slow shading on luminance, limits gain to 2.6×, then uses light bilateral denoising and contrast-limited adaptive histogram equalization (CLAHE). Sharpening is available as an optional third step. The spectrum uses source pixels. A faint raw pattern needs stronger transect agreement and consistent spacing and direction across scales. Faint windows have their own label and do not contribute to the supported-area overlay. The optional Gabor preview on an agreeing window uses its source direction and spacing. The chart continues to show the source. These methods follow the BIO signal-processing lecture (PDF pages 50–51 and 68–72), the fingerprint lecture (PDF pages 35–38), and the original directional enhancement study. [Hong, Wan and Jain](https://biometrics.cse.msu.edu/Publications/Fingerprint/MSU-CPS-97-35fenhance.pdf)

**Automatic enhancement study** runs on a selected crop when you choose **Analyze texture** and draw around a finger area. Detected fingertip crops appear first in **Pipeline results**; selecting one runs the crop search and applies the best-scoring crop's geometry to the NFIQ 2 and enhancement analysis below. The study re-crops the original source pixels, not the normalized or enhanced scoring preview. A fingertip's aligned orientation points up, and the search compares it with rotations of ±12° and ±25°. If no variant scores, the original source crop is analyzed. A compact NFIQ 2 comparison appears in **Results summary**; use its link to open the full, initially collapsed method comparison in the selected-crop analysis panel. The comparison contains 24 finite variants, processed sequentially on a maximum 768 px analysis side: histogram scaling/equalization, three CLAHE strengths, top-/black-hat morphology, median/bilateral/Haar-wavelet/non-local-means denoising, Gabor orientation-bank and source-guided filters, ideal and Butterworth low-pass controls, ridge-frequency band-pass, RAT thresholding, sharpening, Lanczos resizing, and FSRCNN ×2. It also compares the existing lighting stack and ridge-scale local contrast. Course methods reference BIO_03 slides 36–45 and BIO_02 slides 46, 48, 50, 54–55 and 61–72. The reported ridge comparisons reuse fixed source windows and check spacing, direction and band-pass correlation; a method that makes an unverified source window periodic is flagged as possible new structure, not recovered fingerprint evidence. NFIQ 2 is scored sequentially for every same-scale variant when source ridges and a valid scale are available; outcomes are listed per method. Resampling and FSRCNN are deliberately not NFIQ-comparable because their new pixel grid does not add physical capture detail. Crop search maximizes an experimental score and can favor crop or rotation choices; it is not independent evidence that a fingerprint is genuine or that a filter recovered detail.

#### Does sharpening before analysis help?

The detector receives the EXIF-oriented RGB image and, under the Balanced profile, spatial tiles. The source ridge check uses native grayscale pixels from the selected region. For each crop, **Does sharpening help this crop?** compares three paths at the same scoring scale: grayscale with and without an unsharp mask, the lighting stack before and after its final mild sharpening, and ridge-scale contrast with and without an initial unsharp mask. The initial unsharp mask uses Gaussian σ = 1.2 px and gain 0.8. Both ridge-contrast variants use the spacing measured before sharpening. The primary photo assessment continues to show the unenhanced result.

Run `PYTHONPATH=src python -m bio_scanner.light_direction_audit` with the prepared data and NFIQ 2 installed. The audit writes per-image scores, engine statuses and counts to `results/light-direction-audit.json`. On all 41 development images in Open Images Native, sharpening the whole photo gave 43/73 annotated hand boxes matched at IoU ≥ 0.5, the same total as the original. Unmatched predictions fell from 11 to 9.

The crop experiment uses the first capture from each of the 12 contactless holdout subjects used in the earlier calibration evaluation. Shadows and glare are simulated on each original. The scoring scale, geometry and five reference windows per subject stay fixed across conditions. The filter estimates its spacing from the observed crop. The score delta is the median of the individual paired differences among crops scored both ways.

| Lighting | Crops scored both ways | NFIQ change when sharpening before ridge contrast | Reference patterns retained without → with sharpening |
| --- | ---: | ---: | ---: |
| Original | 12/12 | −6 | 60 → 60 of 60 |
| Shadow | 12/12 | −5.5 | 60 → 60 of 60 |
| Deep shadow with noise | 11/12 | +3 | 45 → 36 of 60 |
| Clipped glare | 12/12 | −4.5 | 48 → 49 of 60 |

On the fixed 102 × 98 px medal fingertip, sharpening before ridge-scale contrast lowered the score from 42 to 35. Both variants retained all five reference windows. In deep shadow a higher score coincided with worse agreement with the known clean pattern. These results support keeping sharpening available for comparison.

**Capture angle.** The angle experiment renders a matte sinusoidal surface at equal mean brightness with fixed noise. At 40° from the surface normal, light projected across the ridges produced 21.5 gray levels of modulation at the true ridge frequency. Light along the ridges produced 0.02. This tests the effect of illumination direction on an ideal surface. Real fingers have curved ridges, skin reflectance and highlights. NIST describes how the illuminated flank and shadow can shift within a ridge as the local angle changes. [NIST guidance, §6.1](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.500-305.pdf)

On the two real phone pairs, flash changed the fraction of each raw crop with corroborated ridge texture from 0% to 46.8% and from 10.0% to 10.2%, respectively. None of the four crops produced a numeric NFIQ score with these variants. These captures have flash labels but no measured lamp angle. They establish neither an optimum angle nor a general penalty for frontal flash.

#### Ridge-scale contrast calibration

OpenAI Codex (GPT-6) assisted with implementation, calibration experiments and regression tests. All biometric images were processed locally.

The filter subtracts a Gaussian local mean (σ = 1.5 times the median observed ridge period), then scales the residual by its local RMS contrast. A 2-gray-level noise floor and a 10× gain cap limit amplification. Constant inputs remain constant. The median period comes from corroborated windows in the raw crop. Source and filtered images use the same scoring dimensions and scale. A measured reference line takes priority. With unknown physical scale, the experiment normalizes the observed period to 10 pixels at nominal 500 PPI. The study compares a reduced analysis raster with an unenhanced copy at the same resolution.

On the full contactless reference manifest, we used the lexicographically first capture per subject and its registered crop. All 38 development subjects were used for parameter selection. No model was trained. Among target RMS values 24, 40 and 56 gray levels, 40 gave the highest development utility (32.34). Utility averages the score multiplied by the fraction of fixed source windows retained over **all** subjects, with zero contribution from unscored inputs. It is a selection metric. The table reports actual engine scores separately. We fixed the setting before running the 12 disjoint holdout subjects.

| Held-out processing | Crops scored | Median among scored | Sampled source windows retained |
| --- | ---: | ---: | ---: |
| Unenhanced | 2/12 | 30 | 60/60 |
| Lighting stack | 9/12 | 30 | 60/60 |
| Ridge-scale local contrast | 12/12 | 32 | 60/60 |

On the nine crops that both filters scored, the median paired change from the lighting stack was +4 points (six increases, three decreases). On the six-subject degradation audit the new filter and raw both retained at least half the reference windows through blur σ = 3 px. The existing lighting stack reached 4 px. The audit also runs four strengths each of bilateral skin smoothing and unsharp masking. Raw and both filters passed at the strongest tested smoothing and sharpening levels.

Across all 243 available captures from the same 12 held-out subjects, raw scored 78, the lighting stack 220 and local contrast 243. Among the 220 pairs scored by both filters, the median change was +1 point (114 increases, 16 ties, 90 decreases). Local contrast retained 1,214 of 1,215 sampled source patterns. The median among scored inputs was 46 raw, 43 with lighting and 42 with local contrast. These medians describe different subsets because the engine rejected different crops. The strongest gain was scoring coverage. Repeated captures share subjects.

As a check on physical scale, we applied the nominal 10-pixel ridge assumption to one registered crop from each of 15 held-out optical-scan subjects. All 15 had metadata near 500 PPI. Ridge spacing implied 312–438 PPI, with a median absolute relative error of 22.8%. The photo inspector therefore labels ridge-normalized scores as experimental and reports a physical measurement only when a reference scale is available.

For the medal photo's registered 102 × 98 px exposed-pad crop, raw and lighting were rejected. Local contrast scored 42 and retained five of five sampled patterns. On the larger featured rectangle the lighting stack scored 44 and local contrast 35. Engraved metal scored 16 and fabric 20 with local contrast. Inspect the anatomical region before interpreting a photo score. In seven previously shortlisted HaGRID crops with saved coordinates, the new filter scored two. On sample `2f356dcd-6d6f-4123-b91f-485b587a8129` the lighting score was 27 and local contrast scored 45. These selected examples illustrate behavior. They do not estimate the success rate across ordinary photographs.

Run these commands inside the project environment with NFIQ 2 and the prepared datasets. The scene check also reads the existing HaGRID showcase report. Outputs contain metrics and crop coordinates.

```bash
export PYTHONPATH=src
python -m bio_scanner.contrast_calibration --output results/contrast-development.json
python -m bio_scanner.contrast_calibration --holdout-strength 40 --output results/contrast-holdout.json
python -m bio_scanner.contrast_calibration --holdout-strength 40 --all-captures --output results/contrast-holdout-all.json
python -m bio_scanner.contrast_calibration --optical-scale-check --output results/contrast-scale-check.json
python -m bio_scanner.contrast_calibration --scenes --output results/contrast-scenes.json
python -m bio_scanner.enhancement_audit
```

The paired-phase mask is a lecture-guided prototype, not an exact reproduction of Hong's filter: the slides show an 11 × 7 mask, a 180° phase pair and a threshold, but do not specify the complete mask coefficients or threshold. The prototype uses a source-supported local orientation/period and an explicit response threshold. Source-guided methods are skipped when the selected crop has no corroborated ridge frequency. The FSRCNN ×2 preview uses the checksum-verified OpenCV `FSRCNN_x2.onnx` model; Docker downloads it during build, or download it locally with `PYTHONPATH=src python -m bio_scanner.download_model --enhancement`. This general-image model may synthesize plausible-looking detail, so its output is for visual comparison only.

Reproduce the controlled degradation study with `PYTHONPATH=src python -m bio_scanner.enhancement_audit`. It compares fixed, known ridge windows from six controlled contactless subjects (18 source windows) after blur, downsampling, JPEG compression and simulated lighting, and checks medal-photo pad/metal/fabric/background controls. A threshold is the strongest tested degradation where at least half the fixed windows still pass the ridge-repeat test and match the clean source's spacing, direction and band-pass correlation. The current small controlled sample keeps raw ridges through Gaussian σ=3 px; the lighting stack and strong CLAHE reach σ=4 px. No method shifts the downsampling or JPEG thresholds. Non-local means makes the blur threshold worse (σ=2 px), and strong CLAHE is particularly harmful in the deep-shadow control. On the medal image, metal and fabric already contain cross-scale periodic texture, so spectral support alone cannot establish that a pattern is a fingerprint. These controlled results are not evidence of general improvement on uncontrolled photos. Full rates and per-method thresholds are in `results/enhancement-audit.json` and the browser's **Enhancement threshold audit**.

**Lighting comparisons** on the **Controlled captures** page groups simulated lighting variants of the same reference crop and the two public flash/no-flash phone pairs. Use **Inspect reference crop** to assess the supplied rectangle. Simulation holds the crop, pose and camera detail fixed, while the real phone pairs provide a small capture check. Larger smartphone-lighting datasets such as [RidgeBase](https://www.buffalo.edu/cubs/research/datasets/ridgebase-benchmark-dataset.html) and the [full FNF database](https://github.com/FNFDatabase/Flash-Non-Flash-Fingerphoto-Database) require signed agreements.

The audit selects windows from one clear contactless frame per subject and applies each lighting condition to the same pixels. A window matches when the processed signal passes the ordinary repeat test, its spacing and direction agree with the clear capture, and its band-pass correlation to the clear pixels is at least 0.6. The report also includes flat, edge, engraving, fabric and background controls. Use the 12 existing references or extract the additional 38 subjects from the downloaded Hu and Zhou archive before running it.

```bash
mkdir -p data/lighting/sources
7z x -y data/fingerprint-reference/source/DS1.7z -odata/lighting/sources '-ir!*/raw/*_2_1_0.jpg'
PYTHONPATH=src python -m bio_scanner.lighting_audit
```

The report is saved at `results/lighting-audit.json` and shown under **Lighting and enhancement**. On the 38 additional subjects, the deep-shadow simulation preserved 155 of 190 reference windows before processing, 162 with the lighting stack, and 146 with added sharpening. For simulated clipped glare, the same counts were 150, 149, and 148. These tests measure whether known texture survives the simulated image changes.

**Fingertip recovery** runs on every photo, next to the hand landmarks, and reports the rounded fingertips that the landmarks did not trace. It uses two locators on the skin silhouette. **Finger silhouette** follows a shaft that is clipped by the frame. **Skin outline** finds rounded ends anywhere on the outline, so it also covers fingers that are cut off by a held object: a free end must turn back on itself with both flanks running on behind it, and touching fingertips are split at the notches between them. A skin outline candidate needs foreground across the proposed pad as well as a tip predicted by RTMPose in both a wide and a tight framing. Checking the pad itself rejects contours whose crop falls across an occluding object. If the full pad fails the foreground check, a half-size crop can still be reviewed when the exposed tip has stronger foreground support and enough source pixels. On a grayscale photo, skin is what differs from the plain backdrop by more than a cutoff. Otsu's threshold can fall between a hand's dark creases and its light pads, so the cutoff is capped at five times the backdrop's own 99th-percentile noise, and never goes below 22 gray levels. On a monochrome palm the uncapped cutoff of 69 had removed the fingertip pads. A finger silhouette cap must also be one finger: across the filled outline just behind the tip, the run through its center has to cover at least 0.55 of the cap width. Without this check an arm and hand clipped by the frame were fitted as one long "finger" whose cap spanned several separated fingers. A finger silhouette candidate, or any candidate when the pose model is missing, is kept when a plain backdrop surrounds it, or when its pad shows ridge texture. When neither locator finds a candidate and the landmarks found no usable hand, **Ridge texture** marks a texture-supported pad instead. Texture-only candidates require a contained skin-colored region and ridge evidence corroborated across scales. The review crop takes its orientation and bounds from the local foreground shape, limiting excess width where adjacent fingers merge while retaining context around the ridge patch. Recovered crops have unverified finger names and pad sides and stay in the review stage. Use **Select area** and **Analyze area** to focus on visible fingers in a cluttered photo.

In the earlier comparison on 41 Open Images development photos, recovery kept every landmark region and added 13 unreviewed candidates: 10 from the skin outline, 8 of them inside a labeled hand box; 1 from the finger silhouette; and 2 from ridge texture. The last 3 lie outside every labeled hand box. Before the pose check, the backdrop and texture rule added 48 candidates there, 7 of them inside a labeled hand box.

The original full-pad foreground check removed two broad candidates on the medal photo and one candidate inside a hand box on 96 development photos. The smaller-pad check restored the exposed lower tip on the medal and the removed Open Images example `4cd1f73feae81747` as smaller review crops. The round metal candidate was still rejected at both available resolutions. Compared with the full-pad check, the smaller-pad check kept the same 19 candidates on 24 contactless frames and the same six false candidates across 40 no-hand controls.

Before the skin outline locator was added, on the same 24 controlled finger-only frames, both the original and expanded recovery found candidates in 17 photos. On the 40 Open Images no-hand controls, the original flagged 0 photos and the expanded version flagged 5 (12.5%), producing six false candidates. The expanded version produced three candidates on the medal photo, including one on the exposed pad, where the original found zero. This is a useful tradeoff for manual review of individual photos. In a separate stress check on one synthetic 48 MP image, peak process memory increased from about 429 MiB to 4 GiB.

**Retry rotated** appears after a scan finds zero hands. It tries up to two quarter-turns using a single-frame pass and maps any landmarks back to the original view. It also works inside a selected area. Whole-image benchmark results stay separate from assisted retries. On the 44 Open Images holdout photos with zero initial detections, rotation added 2 box matches out of 73 labeled hands. Crops guided by annotation boxes recovered 7. HaGRID rotation added 1 match on 14 photos with zero initial detections.

On 30 held-out 11k Hands originals rotated by 15°, 45°, ±90° and 180°, the median orientation difference after realignment ranged from 0.65° to 2.12°. The normalized grayscale difference ranged from 4.68 to 7.12 on a 0–255 scale. These differences measure repeatability against the scan in the original orientation. See `results/alignment-benchmark.json` for individual observations.

```bash
PYTHONPATH=src python -m bio_scanner data/pad-audit/images/pexels-2126879.jpg --regions-dir results/fingertip-crops
PYTHONPATH=src python -m bio_scanner.alignment_benchmark
```

The generated-illustration hint probes run with `PYTHONPATH=src python -m bio_scanner.synthetic_vision --localization --output results/e-infra-localization.json` or `--quadrant-only --output results/e-infra-quadrants.json`. The scanner uses local landmark geometry for real images. The provider probe reports model disagreements and remains a separate experiment.

On 12 generated hands and two generated no-hand controls, both Gemma 4 and Qwen3.8 Flash Next gave the correct location in all 14 quadrant-only cases. When asked for location and rotation together, Gemma gave 8 of 14 correct rotation responses and Qwen gave 12 of 14. Qwen's other two requests hit the output limit before producing an answer.

The **hand geometry** benchmark uses a 24 px palm-span floor, 85% palm-region coverage and a palm-center grayscale Laplacian variance cutoff of 12. The detail cutoff passed 108 of 114 detected clean development photos and 9 of 118 with Gaussian blur σ=1 px. The fingertip stage makes its own decision for each finger.

For the provided gesture photo, the index and middle fingers are extended, but their pads lack enough source pixels. The other fingers stop at the pose, visibility or size checks. The henna scene also yields zero eligible crops. The crowded `test2.jpg` case still misses the foreground palm.

### Fingertip audit

The audit adds 240 COCO-WholeBody validation photos with fingertip annotations and five high-resolution Pexels close-ups. COCO supplies keypoint visibility and coordinates. Its labels support checking localization and annotated occlusions. The close-ups and public FNF samples provide additional source-texture checks; this pilot has no matching ground truth.

```bash
PYTHONPATH=src python -m bio_scanner.download_coco_hands
PYTHONPATH=src python -m bio_scanner.download_benchmarks pad-audit
PYTHONPATH=src python -m bio_scanner.fingertip_benchmark
```

The **Fingertip gate audit** is available in the saved JSON reports. Historical and current measurements are saved in `results/fingertip-before.json` and `results/fingertip-benchmark.json`. The close-up example is [Human Hands by yugdas manandhar](https://www.pexels.com/photo/human-hands-2126879/). The [FNF public sample files](https://github.com/FNFDatabase/Flash-Non-Flash-Fingerphoto-Database/tree/main/sample_images) are kept in the ignored local data directory.

Among 75 annotated occluded fingertips on COCO hands matched to detections, the earlier scanner generated 71 normalized crops. The current stage produces zero. On the 106 explicitly visible reference tips that could be compared with the displayed result, the median position error dropped from 6.30 source px for the raw MediaPipe point to 3.94 px for the displayed fingertip location. The sampled 238 11k Hands photos yielded 1,148 diagnostic fingertip outlines and zero normalized fingerprint crops.

The henna thumb contour now lies on the actual fingertip, the first held-out HaGRID `one` example locates the extended index, and `Hand_0004820` locates all five tips. One of five high-resolution close-ups passed two fingertip pads. Both hands were still detected after applying 4 px Gaussian blur or downscaling to one quarter, and zero pads passed either change. All four public FNF sample crops stopped at the independent texture check. The gate is conservative and still needs evaluation on more confirmed usable fingerphotos.

### Run without Podman

Use Python 3.12 on Linux x86-64. On Debian Bookworm, install `libegl1 libgl1 libgles2 libglib2.0-0 libportaudio2`. Docker also supports the container commands above.
For fingerprint quality, install the [NFIQ 2.3.0 CLI](https://github.com/usnistgov/NFIQ2/releases/tag/v2.3.0) on `PATH`. The x86-64 container includes it.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m bio_scanner.download_model
python -m bio_scanner.download_model --pose
python -m bio_scanner.download_model --enhancement
python -m uvicorn bio_scanner.web:app --host 127.0.0.1 --port 8000
```

The CLI uses the same pipeline. Coordinates refer to the EXIF-corrected original. `--crop` accepts `x1,y1,x2,y2` as fractions and is optional.

```bash
PYTHONPATH=src python -m bio_scanner hands-01-612x612.jpg --profile balanced --annotated preview.jpg
PYTHONPATH=src python -m unittest discover -s tests
```

## Local datasets and benchmark

| Dataset | What is stored locally | Used to measure |
| --- | --- | --- |
| [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) | 232 original validation images in `data/open-images/images/`, including 40 verified no-hand controls. The official bounding-box CSV and image labels are under `source/`. | The match rate at box IoU ≥ 0.5, precision, recall and misses by hand size. The sample is stratified on the largest annotated hand per image, and development and holdout each use 116 images. |
| [HaGRID v2 originals](https://github.com/hukenovs/hagrid#downloads) | Original JPEGs with a short edge of at least 960 px in `data/hagrid-v2/`, plus publisher annotations. | Representative held-out detection checks and a separate large-hand selection for crop and ridge review. |
| [11k Hands](https://sites.google.com/view/11khands/home) | The original ZIP, metadata, and all 11,076 extracted originals in `data/11k-hands/`. The web picker uses a 238-image sample. | Left/right and palm/back labels. The full evaluation uses distinct development and holdout groups of 95 subjects each. |
| 11k Hands degradations | The initial 12 subjects were expanded to 60. The active manifest contains 1,260 images in `data/variants/images/`, including the paired originals and four levels each of scaling, Gaussian blur, JPEG compression, smoothing and sharpening. | Where detection, orientation and region readiness drop as the same images degrade. |

**Recall** is the fraction of annotated hands that received a matching prediction. **Precision** is the fraction of predicted hand boxes that matched an annotation. Each pair must pass 0.5 intersection over union. Multiple predictions around the same hand can count as unmatched boxes.

The saved report is `results/benchmark.json`. It contains profiles, per-image predictions, missed and unmatched box indices, and per-condition counts. The web page reads the same report and the full-archive results in `results/11k-hands-full.json`. Dataset IDs and splits are in the manifests under `data/`. An unmatched prediction is a box that failed the benchmark's one-to-one IoU match against the provided annotation. For 11k Hands, classification accuracy includes upstream misses in the denominator and uses the largest detected hand. Region readiness rates count the tool's screening decisions. The datasets supply detection or side labels and do not supply a verified target for ROI usability.

To reproduce with the built container from the project root, create the two output directories, download the original data and run the benchmark. The source and ZIP are cached locally for repeat runs.

```bash
mkdir -p data results
PYTHONPATH=src python -m bio_scanner.download_benchmarks
podman run --rm --userns keep-id --entrypoint python \
  -v "$PWD/data:/app/data:rw" -v "$PWD/results:/app/results:rw" \
  -e MPLCONFIGDIR=/tmp bio-scanner -m bio_scanner.full_11k --workers 8
podman run --rm --userns keep-id --entrypoint python \
  -v "$PWD/data:/app/data:rw" -v "$PWD/results:/app/results:rw" \
  -e MPLCONFIGDIR=/tmp bio-scanner -m bio_scanner.benchmark --workers 6
```

The benchmark also runs directly with `PYTHONPATH=src python -m bio_scanner.benchmark` in the activated environment. The `data/`, `models/` and `results/` directories are Git-ignored.

### Detector settings

The original profile uses MediaPipe detection and presence thresholds of 0.50. The sensitive single-frame profile lowers detection to 0.20 and keeps presence at 0.50. The balanced profile adds a 3 × 3 grid of overlapping crops covering 45% of each image dimension and deduplicates hands in source coordinates. Development F1 was used to choose the default. Among the tiled candidates tested, the 45% grid reached 66.5% development F1, versus up to 64.9% with four larger tiles and 58.9% for the sensitive single-frame profile.

On the 116 held-out Open Images photos, there were 249 labeled hands.

| Profile | Matched | Missed | Unmatched predictions | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 70 | 179 | 2 | 97.2% | 28.1% |
| Sensitive frame | 86 | 163 | 10 | 89.6% | 34.5% |
| Balanced | 116 | 133 | 35 | 76.8% | 46.6% |

In the historical 384p HaGRID v1 benchmark, the 1,152 images had 1,396 labeled hands.

| Profile | Matched | Missed | Unmatched predictions | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1,187 | 209 | 13 | 98.9% | 85.0% |
| Sensitive frame | 1,245 | 151 | 35 | 97.3% | 89.2% |
| Balanced | 1,342 | 54 | 254 | 84.1% | 96.1% |

### Region readiness and e-INFRA

The full 11k Hands holdout contained 5,654 originals. The scanner marked 4,821 ready, detected a hand but marked the image for review in 764 cases, and detected no hand in 69 cases. The readiness counts describe the scanner's decision. The clean originals, paired strong-blur images and verified no-hand controls provide an additional check with predefined reference conditions. They do not establish forensic usability.

| Reference condition | Ready | Detected, needs review | No hand detected |
| --- | ---: | ---: | ---: |
| 60 clean originals | 48 | 10 | 2 |
| Same 60 images with strong Gaussian blur (σ = 4 px) | 0 | 59 | 1 |
| 20 verified no-hand controls | 1 | 0 | 19 |

The live DSH attachment check used Qwen3.8 Flash Next through the existing e-INFRA provider. The separate `bio_scanner.synthetic_vision` command tests the lightweight image routes with generated illustrations and lists fixture/model disagreements in `results/e-infra-synthetic.json`. The assignment excludes biometric and personal inputs to LLMs. Real scanner inputs and dataset inference run locally. See the [e-INFRA API documentation](https://docs.cerit.io/en/docs/ai-as-a-service/ai-api).

Gemma 4 was the fastest successful route in the ten-image run at a 1.15 s median. It identified all ten hand/no-hand cases and agreed with nine readiness labels. Qwen3.8 Flash Next took a median 3.29 s and agreed with eight readiness labels. Every vision route accepted the clipped-palm example even though most of its palm center was beyond the crop. These are smoke-test measurements on generated illustrations, with latency dependent on the endpoint at the time of the run.

### Additional datasets

The published [11k Hands](https://sites.google.com/view/11khands/home) archive contains 11,076 JPEGs, all at 1600 × 1200. All local copies match the archive bytes. The inspector offers a 238-image sampling of those full-resolution JPEGs. **Open higher-resolution copy** links corresponding Open Images source photos when available. These versions use the [provider's image metadata](https://storage.googleapis.com/openimages/web/download_v7.html) and verified original checksums.

**HaGRID v2 originals** includes `one`, `peace`, `two_up`, `palm`, `four`, `like`, `little_finger`, and `thumb_index`. The current import has 15,479 photos and uses 24.24 GB including annotations. The importer fetches selected JPEG members by HTTP byte range and verifies each ZIP CRC. It keeps the publisher's subject splits and stores one selected capture per subject per gesture and split. Large-hand photos are selected by the annotated hand box. The browser can filter by gesture and selection and shows the native hand box size in pixels. The held-out audit compares the largest annotated hands with a separate fixed-seed sample from the representative selection. [Official HaGRID release](https://github.com/hukenovs/hagrid#downloads)

```bash
PYTHONPATH=src python -m bio_scanner.download_hagrid_native --max-gb 100
PYTHONPATH=src python -m bio_scanner.hagrid_native_audit --workers 8
```

On 128 held-out photos with the largest annotated hands across the eight gestures, the median hand box short side was 479 px. The scanner found corroborated ridge spacing on five photos and returned experimental NFIQ 2 scores on two. On 128 representative photos the median was 206 px and the scanner returned zero scores. These counts describe the sampled photographs and the current scanner. Individual results are in `results/hagrid-v2-audit.json`.

[FreiHAND v2](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) adds 3,960 evaluation images with mask-derived hand boxes and projected 3D joints. Its projected tip overlay marks the reference position even for occluded joints. It supports checking hand geometry. Ridge visibility and matching require separate reference data. At 224 × 224 px the fingers are too small for fingerprint analysis, so FreiHAND is a benchmark only and is not offered in the sample picker.

At box IoU 0.5, the two FreiHAND profiles had similar recall (87.6% Balanced and 87.2% Sensitive frame). Precision was 60.6% and 91.7%, respectively. The paired higher-resolution run changed Balanced box recall from 52.9% to 54.1% on 47 Open Images photos and from 94.6% to 95.9% on 59 historical HaGRID `one` pairs. The Open Images pairs are limited to available higher-resolution source files.

```bash
PYTHONPATH=src python -m bio_scanner.benchmark --dataset open-images-native --workers 6
PYTHONPATH=src python -m bio_scanner.benchmark --dataset freihand --profile balanced --profile full-frame --workers 6
```

The local [IIT Delhi Touchless Palmprint Database V1.0](https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm) archive includes 2,601 native 1600 × 1200 color JPEG camera frames and 2,601 normalized 150 × 150 BMP palm crops. The picker links 2,597 exact camera/crop pairs by side, ID, and capture. The remaining captures and crops are individually browsable. The sensor, image size, and use of controlled fluorescent illumination make this a controlled palm reference. The audit attempts every camera frame for hand and crop screening. The archive copy of right-hand capture `164_5.JPG` has a broken JPEG stream and is recorded as a decode error. Texture uses a fixed-seed sample of one matched capture per labeled palm and the camera pixels of its detected fingertip pads. Periodicity is a scanner measurement, and the release labels hand side and capture.

After extracting IITD under `data/iitd-palmprint/images/`, rebuild its catalog and the **IITD Touchless Palmprint** benchmark with the installed dependencies and models. OneHand10K was removed: its 256 × 256 copies are too small to show a fingerprint.

```bash
PYTHONPATH=src python -m bio_scanner.local_hand_datasets index
PYTHONPATH=src python -m bio_scanner.local_hand_datasets audit --workers 8
```

The per-image audit is saved at `results/local-hand-datasets.json`.

| Check | Local result |
| --- | --- |
| IITD camera frames | 2,596 of 2,600 readable frames had a detected hand, 2,581 had a ready palm crop, and 85 produced one or more fingerprint PNGs. |
| IITD cross-scale periodic signal | 184 of 459 detected native palms, 275 of 460 provided palm crops, and 37 of 2,272 located fingertip pads had cross-scale agreement. Another 108 fingertip pads had tentative single-scale evidence. |
| IITD mapped periodic texture | 78 of 459 detected native palms, 134 of 460 provided palm crops, and 16 of 2,272 located fingertip pads met the additional center stability needed to map area. |

IITD raw handedness agreed with 8 of 2,596 detected frames. In a check of every 16th sorted first capture on each side, horizontally flipping the frames changed agreement from 0 of 30 to 30 of 30. The picker serves the stored camera pixels and shows the supplied side label.

The local texture audit uses the [Hu and Zhou 2D and 3D Fingerprint Dataset](https://doi.org/10.5061/dryad.612jm649q). The checksum-verified DS1 contactless and 2D optical archives are under `data/fingerprint-reference/source/`. The **Controlled captures** page offers 24 contactless frames and 24 optical scans from the same 12 subjects, with two captures per sensor. On central crops, the map found supported texture in all 24 original contactless frames and in 3 of 24 after 4 px Gaussian blur. Optical scans retained support in all 24 after the same blur. These results describe texture in the fixed crops. They do not measure identification accuracy.

```bash
PYTHONPATH=src python -m bio_scanner.texture_audit
```

The **Partial texture checks** table uses `results/texture-audit.json`. The reference study is documented by Zhou et al., [Performance evaluation of large 3D fingerprint databases](https://doi.org/10.1049/el.2014.1927), [Performance Evaluation of 2D to 3D Fingerprint Recognition](https://doi.org/10.1109/CISP.2013.6743956), and *A Benchmark 3D Fingerprint Database—Invited Paper* (FSKD 2014). The release license is in `data/fingerprint-reference/source/license.pdf`.

- [RidgeBase](https://www.buffalo.edu/cubs/research/datasets/ridgebase-benchmark-dataset.html) provides cropped fingers from smartphone captures after submission of the provider's agreement.
- [UNFIT](https://www.iab-rubric.org/resources/biometric-datasets/fingerprint) provides annotated unconstrained fingerphotos from 45 smartphone models. A signed institutional agreement is required for the archive password.

### NFIQ 2 fingerprint quality

The crop inspector shows the [NIST NFIQ 2](https://www.nist.gov/services-resources/software/nfiq-2) score from 0 to 100, the scoring dimensions, and any reason scoring stopped. It reports outcomes for outlined fingertips in review as well as for exportable crops. On an optical scan under **Controlled fingerprint references**, click **Score optical reference** to use the scan's capture resolution. On a photo, **Inspect texture** runs quality analysis on a rectangle drawn around a single visible finger pad.

NFIQ 2 is calibrated for 500 PPI contact fingerprints. With no reference-line calibration, the photo experiment maps the median corroborated ridge spacing to 10 px in the scoring raster. This is a normalization assumption. Physical PPI stays unknown. When the crop has mapped texture and the original reaches the engine, the inspector also shows the result for the same crop after the lighting stack. It records both outcomes. The scanner bounds the input to 799 × 999 px and lets NFIQ 2 assess smaller nonempty crops. FingerJet can reject an image for too few minutiae or too little foreground. Photo scores are experimental. [NFIQ 2 small-crop implementation](https://github.com/usnistgov/NFIQ2/pull/309) · [NIST contactless guidance](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.500-336.pdf)

After the original results appear, **Automatic crop search** evaluates outlined fingertips and any manually drawn rectangle in the background. It processes one crop at a time and prioritizes the selected crop. The search tries tighter and larger crops, offsets, and rotations. It fits each crop within the source frame and tests unenhanced and lighting-corrected versions, plus ridge-scale local contrast when the source supports a spacing estimate. On photos without measured scale, selected variants also test 8 and 12 px ridge pitch. The inspector shows the original assessment alongside the highest-scoring raster, its position on the original, and every trial. The best score describes this set of trials.

The saved **NFIQ 2 quality audit** compares 24 optical scans and their blur and resolution variants, 24 contactless reference crops, and selected photo cases. On the contactless reference crops, the engine returned scores for 5 of 24 unenhanced crops and 22 of 24 with the lighting stack. For the medal photo, FingerJet rejected the unenhanced second fingertip candidate and detected six candidate minutiae on the lighting-corrected counterpart, which scored 39. The IITD `right-078_5` thumb shows corroborated spacing but FingerJet rejects its 101 × 136 px scoring input. The individual outcomes are in `results/nfiq2-audit.json`. To reproduce the audit with the prepared datasets and models, run:

```bash
PYTHONPATH=src python -m bio_scanner.nfiq2_audit
PYTHONPATH=src python -m bio_scanner data/pad-audit/images/pexels-2126879.jpg --nfiq2
```

### Rank the selected dataset

Choose a dataset and filter in the photo picker, then open **Rank a collection**. Choose **All** or a smaller photo count and press **Analyze & rank**. The whole current dataset and filter are selected by default; smaller subsets are an explicit choice, in picker order. The existing full ranking pipeline analyzes exactly that selection, shows progress and sorted results, and links each photo back to the inspector with its dataset and filter. **Stop** ends the job while keeping finished results. Nothing starts automatically. A saved result is labeled as saved; pressing the button runs a fresh analysis. Full analysis can take several minutes.

The selected originals stay in place. The output contains an ordered index, CSV/JSON and symbolic links. The browser marks the source crop behind a score and shows the reason for the order. The NFIQ score and repeated source texture are review aids, not a validated probability of identification. The visible **Current photo** summary under **Pipeline results** describes the photo just analyzed and the selected crop. Saved dataset summaries and benchmark panels are no longer loaded into the scanner page.

By default the web demo stores its generated ranking in `/tmp/bio-scanner-ranking-demo` inside the container. For a persistent ranking with links that also work on the host:

```bash
mkdir -p results/presentation-ranking
podman run --rm --userns keep-id -p 127.0.0.1:8000:8000 \
  -v "$PWD/data:/app/data:ro" -v "$PWD/results:/app/results:ro" \
  -v "$PWD/results/presentation-ranking:/app/ranking:rw" \
  -e BIO_SCANNER_RANKING_OUTPUT=/app/ranking \
  -e BIO_SCANNER_RANKING_LINK_ROOT="$PWD/data/pad-audit/images" bio-scanner
```

The controls follow the selected dataset and filter. Each selection has separate saved results. The general collection API requires the dataset explicitly and never falls back to the demo. Every dataset offered in the picker, including reference and detection-only sets, can use the collection ranker. One collection job runs at a time. Set `BIO_SCANNER_DATA_LINK_ROOT` to the host data folder for portable links from other datasets. The CLI below also accepts arbitrary local folders.

### Per-photo review value

**Source-check policy 2:** the previous selected-patch test could label an entire FFT output as preserved after matching one patch. The [full-grid audit](results/pattern-authenticity-audit/RESULTS.md) reproduces that failure. Weak-source and output-dominated results are excluded from automatic selection/ranking; their numeric NFIQ values remain visible as **diagnostic only**. NFIQ assesses fingerprint-image quality, not whether an arbitrary processed pattern is a fingerprint. Saved rankings from earlier rules are marked as outdated until explicitly reanalyzed.

Opening a photo automatically scans all four quarter-turn orientations, merges repeated hand detections, and searches the fingertips of every hand plus recovered/estimated candidates. For each searchable pad it tests crop sizes, positions and rotations, then runs the full enhancement comparison. The progress panel reports completed, failed and unsearchable candidates. Source-supported pads that pass the existing outline, size, pose and clipping checks come first; unconfirmed pads remain candidates, then NFIQ score breaks ties; enhancement methods must pass the full-grid source check to enter automatic selection. The check retains every source window, including weak areas as controls, and compares retained, lost and unmatched texture areas. It accepts fully matching results or results whose retained source area outweighs both lost source area and unmatched output area. Partial results are labeled; this is a working review rule, not validated fingerprint detection.

The strongest eligible result opens automatically, including its processing preview. A result can remain unenhanced when the processed outputs do not pass the source checks. Completed finger analyses are cached for the current photo, so switching fingers does not repeat those requests. Choosing a hand/finger or drawing an area keeps that selection while the remaining work finishes; **Show best found** resumes following the automatic best. The JSON download includes per-candidate search status and best-result metadata.

The page opens on the photo inspector. The **Current photo** summary is visible directly under **Pipeline results**, with the filename of the analyzed photo. The saved-study and benchmark panels are removed. The photo summary is a local rule-based assessment: it shows the original detail, source crop size, quality score, and limits of the crop checks. The initial photo result and the currently selected crop stay separate.

- **Review first:** strong repeated detail in the original crop, a located outline with no blocking size/pose/overlap/clipping check, and a numeric quality result.
- **Possible detail:** promising original detail, with scoring or geometry still uncertain. A manually selected area keeps this limit because selection alone does not verify a finger outline.
- **Weak candidate:** a candidate exists, but its source detail is too weak. A high NFIQ score cannot upgrade it by itself.
- **No promising pad found:** this run did not locate one; a detection miss remains possible. Incomplete analysis and failed analysis have their own labels.

The collection view applies the same groups before sorting by quality. `review.csv`, the `review_order` index in `ranking.json`, and the `review/` symbolic links include promising unscored candidates. The previous `ranking.csv`, `ranked/` and `unscored/` score outputs remain available. CSV includes the rule version and reason. This is a transparent review policy, not a probability of identification; the 5% source-support rule still needs evaluation against human-reviewed labels.

### Rank a photo collection

`bio_scanner.app.rank` drives the **actual running photo inspector in Chromium**. It opens the original photo, waits for the UI's complete automatic search and exports the UI's chosen score, method and source crop. It does not implement another winner selector. The source-file SHA-256 is checked against the bytes loaded by the browser. The full UI searches all four quarter-turn orientations, every searchable hand/finger and the same crop/enhancement variants used interactively.

**Start the inspector first**, using the named container above. For an arbitrary photo folder, a second container can share its network namespace and drive that server:

```bash
mkdir -p ranking
podman run --rm --userns keep-id --network container:bio-scanner-review \
  --entrypoint python \
  -v /path/to/photos:/in:ro -v "$PWD/ranking:/out:rw" \
  bio-scanner -m bio_scanner.app.rank /in /out --jobs 2 --timeout 30 \
  --link-root /path/to/photos
```

The ranker requires Chromium and a reachable UI server (`BIO_SCANNER_URL`, default `http://127.0.0.1:8000`). Chromium, Playwright and its runtime dependencies are included in the image. A standalone rank-only container without a server cannot run this workflow. The low-level `python -m bio_scanner PHOTO --nfiq2` command runs base detection/crop/quality analysis; it does not execute the browser's complete automatic search.

Input folders are searched recursively, including hidden folders. Originals are never copied or edited. The outputs are:

- `review.csv` and `review/`: review-group order, then the UI-selected score and source support. A promising unscored crop can remain ahead of a weak candidate.
- `ranking.csv` and `ranked/`: saved numeric-score diagnostics and links to the original files. Use the review order for inspection; numeric order alone can promote fabric or hair.
- `ranking.json` and `results.jsonl`: actual UI results, input hash, selected source polygon, timings and scheduler records. The raw `ui_result` contains the automatic choice and all crop-search results.
- `unscored/`: links for completed reports without a numeric score and for separately recorded failures.

`--link-root` substitutes the host input path in links. `--jobs` controls parallel browser analyses; memory admission/reserve checks still apply to the CLI scheduler. `--timeout` is minutes per photo. Finished results are retained on interruption and can be resumed; `--rerun` explicitly starts over. Scores are experimental review aids, not identity decisions.

#### Large-bank execution and acceleration

The archived run used `bio_scanner.app.ui_batch`: a lightweight geometry screen fed qualified photos into 16 full-UI browser workers, prioritising wild photos and larger native pads. Its screen is **not** a full-analysis negative. At cutoff, deferred and incomplete photos remain explicitly separate from completed reports. The current run records and source-hash checks are under `results/ui-parity-restart/`.

`BIO_SCANNER_INFERENCE_WORKERS` can run independent copies of the unchanged inference backend. HAProxy forwards the four analysis POST endpoints to that pool, while one coordinator owns collection state. This avoids serialising every request through one pose-refinement model. The run used six backend workers with an aggregate 16-logical-CPU limit; this is a throughput setting, not a different fingerprint algorithm.

MediaPipe can use the GPU with `BIO_SCANNER_DEVICE=gpu` and working host NVIDIA/EGL access. The inspected run reported the RTX 4050. RTMPose refinement, spectral checks, enhancement and NFIQ 2 still run on the CPU. The default CPU mode remains available without GPU device bindings. The response cache is keyed by source bytes, parameters and computation/model/device revision, and is shared by interactive and batch requests. Cancelled searches are not cached as completed results.

Older score-only rankings are historical outputs. They must not be substituted for the current UI result or the new visual review.

## Assignment stages

**Current photo** updates when a photo is analyzed. The selected-crop assessment and live enhancement results update after **Analyze texture** or after a searched crop is applied. The old top-level **Results summary** was a static file generated from saved dataset reports, not a live photo summary; it has been removed from the page together with the benchmark sections.

The offline `bio_scanner.app.study_summary` script can still organize text-only report facts for project documentation. Its output (`src/bio_scanner/app/static/study-summary.json`) is no longer fetched by the web page. Benchmark scripts and report files remain available for reproducibility outside the scanner UI.

| Stage | Reuse | Project code |
| --- | --- | --- |
| Detect hands and landmarks | Google's [pretrained MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) gives up to a configurable number of hands, 21 keypoints per hand and left/right predictions. | The current model uses still-image mode, EXIF orientation and optional overlapping tiles. Evaluate handedness on mirrored inputs and report assisted crops separately. |
| Classify palm/back and extract regions | [OpenCV](https://docs.opencv.org/4.x/) for geometry and warping. | The current baseline uses wrist and finger-joint geometry and reports ambiguous views as unknown. Validate region placement with independent annotations and compare against a small classifier if needed. |
| Assess quality | OpenCV, NumPy and the [NFIQ 2 CLI](https://github.com/usnistgov/NFIQ2). | Reports source pixel dimensions, scale provenance, ridge periodicity and NFIQ 2 outcomes. Compare experimental photo scores with matching results when available. |
| Compare with references | [Competitive Code](https://research.polyu.edu.hk/en/publications/competitive-coding-scheme-for-palmprint-verification/) for palms and [SourceAFIS](https://sourceafis.machinezoo.com/) as the existing fingerprint matcher to pilot. | Implement the palm descriptor with OpenCV's Gabor filters, build a reference gallery and call the fingerprint matcher through a small adapter. Carry capture scale into fingerprint matching where known. First measure 1:1 similarity on distinct samples, then use the same scores for reference lookup. Validate acceptance and rejection for each modality. |

MediaPipe runs with pretrained weights. The only planned training is a small palm/back or quality classifier if it improves the validation result. For the weighted-signals idea, first compare a simple quality rule against the strongest individual feature. Then test logistic regression over original crop width, blur, contrast and ridge periodicity, using matching success on the training set as the target and choosing the operating threshold on validation.

### Web and CLI contract

The web page takes the original photo and **analyzes the whole image by default**. An optional **Select area** action lets the user draw a rectangle around one hand and run analysis again. The browser sends the original file and rectangle coordinates, so MediaPipe can focus on a small hand without losing pixels to a browser export. The server crops after applying the same orientation as the preview, maps detections back to the full image, and reports scale in original pixels. The crop can be cleared to restore the whole-image view.

The inspector shows aligned regions, texture diagnostics and NFIQ 2 quality. Reference similarity and identification verdicts are planned.

The CLI, web app and benchmarks share the base analysis function. The browser additionally orchestrates full automatic crop/enhancement search; collection ranking drives that real browser workflow. The CLI defaults to the whole image and can take the same optional crop. Automatic coverage uses whole-image cases plus fixed crop rectangles, including a multi-hand image where the rectangle selects one hand. Check coordinate mapping with an EXIF-rotated image. For a crop-vs-full-image comparison, use existing annotation boxes or rectangles fixed in advance, and report assisted detection separately from automatic detection.

## Experiment

1. **Freeze subject splits.** For 11k Hands, start with 114 train, 38 validation and 38 test subjects before any filtering. Save the seed, sample IDs and final counts. Keep every image and derived variant from a subject in the same split. Use separate captures for gallery and probes. For a supplemental fingerprint benchmark, preserve its subject-disjoint test split if provided and allocate validation from its development subjects. Confirm subject separation from the metadata.
2. **Check a small set of originals.** Review a few dozen images for landmark placement, ROI alignment and visible ridges. Use the dataset's existing labels where available. For 11k Hands, obtain clean bounding-box candidates from the provider's masks or foreground segmentation on the uniform background, spot-check them, and carry those boxes through the synthetic transforms. Keep reference annotations independent of MediaPipe. Check whether NFIQ 2 and the existing matcher return meaningful results on clean fingertip references before tuning an enhancement pipeline.
3. **Generate degradations in a script.** Use the original plus at least four levels each for downscaling, Gaussian blur, JPEG compression, skin smoothing and sharpening. Initial settings for validation include palm widths of 256/128/64/32 px where supported by the original, blur σ of 0.5/1/2/4 px at fixed scale, and JPEG quality of 90/70/45/20. Use four fixed strengths for each social filter. Transform the image before detection and keep the canvas size fixed for the distance simulation. Report Open Images results separately as an external scene check with natural variation.
4. **Measure where stages fail.** Report detection recall and false detections, balanced classification accuracy and coverage, and ROI overlap on the reviewed subset. For matching, report true accept rate at a preselected false accept rate where sample sizes support it, plus rank-1 and rejection performance for gallery lookup. Show conditional per-stage results and end-to-end success that counts upstream misses. Choose model settings, thresholds and the success criterion on development data. On the held-out test set, use the fixed criterion to bracket the smallest passing image size or strongest passing degradation. Report cases that already fail at full resolution or pass every tested level.
5. **Test enhancement on the same inputs.** Compare the original degraded crop with CLAHE, Gabor filtering and bicubic upscaling. Use the paired clean input to check whether apparent ridge detail agrees with the source, and use distinct reference captures for actual matching. Check true and false matches as well as the quality scores. Use the recorded configurations and seed to regenerate all results and figures from one script.

## Implementation order

1. **Data and CLI pilot.** Use Python 3.12 as the starting target. Confirm clean installation and pin dependency versions. Run MediaPipe on a small 11k Hands sample and a handful of Internet scenes. Try NFIQ 2 and SourceAFIS on known pairs from the available fingerprint benchmark. Confirm example cases for a usable palm, weak fingertip and missed hand.
2. **Benchmark.** Implement the split manifest, degradation runner, per-stage metrics and enhancement comparisons. Keep data and model weights outside the submission and document where to obtain them.
3. **Web and container.** Reuse the CLI core in [FastAPI](https://fastapi.tiangolo.com/tutorial/request-files/) with a plain HTML upload form and a crop preview. Ship one CPU Docker/Podman image with the dependencies and mount the data and model assets locally. Verify a clean build and run, whole-image and crop uploads from a phone, and experiment reproduction.
4. **Submission.** Package source, pinned `requirements.txt`, a verified setup and run guide, the 1–5 page `doc.pdf`, slides, flyer or video link, and Dockerfile. Keep the ZIP under 10 MB.

Use [MetaCentrum](https://docs.cerit.io/en/docs/ai-as-a-service/ai-api) for text-only prototyping help if useful. The pretrained detector runs locally without an API key. If we add a second local model later, record its disagreements alongside the HaGRID review cases. The documentation will state which LLMs were used and for what. The assignment excludes uploading biometric or personal data to an LLM. The post-run visual audit was AI-assisted at the user's explicit request; this restriction and the need for independent confirmation are recorded in the [assignment audit](doc/assignment-audit.md).

## Source layout

```text
src/bio_scanner/
  __main__.py       single-photo CLI
  core/             detection, landmarks, crop geometry, main pipeline
  quality/          texture, scale checks, NFIQ, crop search, enhancement
  datasets/         data/model downloads and indexing
  evaluation/       benchmarks and calibration experiments
  app/              web API, collection jobs, ranking and study summary
    static/         browser HTML, CSS, scanner.js and collection.js
  _compat.py        original flat import/command names
```

New code should use these package paths. Existing commands such as `python -m bio_scanner.rank`, `python -m bio_scanner.benchmark` and `uvicorn bio_scanner.web:app` remain supported. The corresponding new paths are `bio_scanner.app.rank`, `bio_scanner.evaluation.benchmark` and `bio_scanner.app.web:app`.

### Browser regression check

After browser changes, rebuild and restart the app on port 8000, then run `tests/browser_ui.cjs` with Playwright available (`PLAYWRIGHT_MODULE` can point to an existing Playwright installation). This exercises repeated refreshes, old image links, stale-asset rejection, real analysis rendering, and desktop/mobile image bounds. Screenshots mask photo elements.

The HTML is served with `Cache-Control: no-store`, and CSS/JS links carry content hashes so ordinary refreshes cannot combine assets from different builds.
