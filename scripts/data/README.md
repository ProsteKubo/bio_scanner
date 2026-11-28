# Frozen experiment inputs

These JSON files contain file names, source labels, subject splits, registered crop rectangles and SHA-256 hashes. They contain no image pixels. They describe the subsets used by this project, rather than a fresh random download from each dataset.

- `open-images.json`: 232 annotated scene photos (116 development / 116 holdout).
- `11k-hands.json`: 238 pilot photos from 60 subjects. The existing full-11k module extends those subject splits to all 190 subjects before generating degradations.
- `coco-hand.json`: 240 independently annotated fingertip test images.
- `fingerprint-reference.json`: the historical 48-image controlled subset (24 contactless frames, 24 optical scans).
- `fingerprint-reference-full.json`: 1,016 DS1 raw contactless frames and 2,460 optical images, with frozen subject partitions and crop rectangles. The quality experiment uses one contactless capture from each of 38 development and 12 held-out subjects, then separately all 243 captures of those held-out subjects.
- `dryad-files.json`: archive URLs and SHA-256 digests from the publisher's version 270838 API. Only DS1 and the optical archive are needed. Direct access may require manually downloading the named archives from the dataset page.
- `open-images-native.json`, `open-images-closeup.json`, `open-images-original-urls.json`: the higher-resolution original-photo subsets and provider URLs.
- `pad-audit.json`: the five Pexels originals and exact download parameters.
- `hagrid-v2.json`: the 256 historical native-audit photos plus the approved Showcase photo; `showcase-hagrid.json` contains only that demo original. ZIP paths, CRCs and byte hashes let the preparer fetch the original archive records without downloading the entire gesture bank.
- `extra-inputs.json`: the public FNF samples and fixed raw lighting-study frames.
- `matching-confirmation-policy.json`: the additional optical cohort (subjects 51–65), fixed threshold 40 and gallery/probe roles. `prepare_confirmation.py` extracts these 60 scans from the same verified optical archive.

The 48-image reference subset and full reference experiment have different historical protocols. Do not combine them into one purported independent final test. These data have already informed project development. The optional matcher has its own subject-disjoint protocol and an additional unused-subject confirmation; see `doc/reference-matching-plan.md`.

The full reproduction suite also downloads the existing HaGRID v1 sample mirror through the versioned downloader (seed 41). It does not need the 35,394-image exploratory bank, ISPFDv2, UNFIT, COLFISPOOF or a full IITD release. IITD samples already present locally add optional photo diagnostics to the NFIQ audit; they do not change its 24-scan reference table.

Use `python3 scripts/prepare_data.py --profile demo|quick|full`. Add `--check` to verify existing bytes and metadata without downloading. Existing larger catalogs and original files are preserved. A provider failure or changed checksum is reported as an error rather than replaced with a lower-resolution or different image.
