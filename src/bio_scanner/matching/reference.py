"""Compare the existing selected source crop with an evaluated local reference gallery."""
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from threading import RLock

from bio_scanner.core.pipeline import load_image, ScaleEstimate
from bio_scanner.matching.engine import Engine, MatcherError, VERSION
from bio_scanner.quality.nfiq2 import scan_ppi
from bio_scanner.quality.nfiq_search import Crop, validate_crop


def gallery_path():
    return Path(os.environ.get("BIO_SCANNER_REFERENCE_GALLERY", "results/reference-matching/reference-gallery.json"))


def pixel_digest(image):
    gray = image.convert("L")
    return hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()


def reference_samples(data):
    path = gallery_path()
    if not path.is_file(): return []
    gallery = json.loads(path.read_text())
    enrolled = {r["subject"] for r in gallery["entries"]}
    samples = []
    for row in gallery["samples"]:
        path = data / row["file"]
        if not path.is_file(): continue
        dataset, file = row["file"].split("/", 1)
        role = "Gallery" if row["capture"] == 1 and row["subject"] in enrolled else (
            "Enrolled probe" if row["subject"] in enrolled else "Unknown-person probe")
        samples.append({"id": row["id"], "source_dataset": dataset, "file": file,
                        "label": f"{role} · Subject {row['subject']} · Right index · Capture {row['capture']}",
                        "group": "Optical scan", "capture_type": "contact_scan", "texture_crop": [0, 0, 1, 1]})
    return samples


class ReferenceGallery:
    def __init__(self):
        self.path = gallery_path()
        self.engine = Engine()
        self._gallery = None
        self._pixels = {}
        self._lock = RLock()

    def _load(self):
        if self._gallery is not None:
            if self.engine._process is None: self.engine.gallery(self._gallery["entries"])
            return self._gallery
        if not self.path.is_file(): return None
        gallery = json.loads(self.path.read_text())
        if gallery["engine"] != VERSION or len(gallery["entries"]) != gallery["gallery_size_calibrated"]:
            raise MatcherError("Reference gallery does not match its calibrated matcher or gallery size; regenerate it")
        if not isfinite(gallery["threshold"]) or gallery["threshold"] < 0:
            raise MatcherError("Reference threshold is invalid")
        root = Path(os.environ.get("BIO_SCANNER_DATA", "data")).resolve()
        for row in gallery["entries"]:
            original = (root / row["file"]).resolve()
            if not original.is_relative_to(root) or not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest() != row["sha256"]:
                raise MatcherError("A gallery original is missing or changed; regenerate the reference experiment")
            self._pixels[row["id"]] = pixel_digest(load_image(original))
        self.engine.gallery(gallery["entries"])
        self._gallery = gallery
        return gallery

    def status(self):
        if not self.path.is_file():
            return {"available": False, "reason": "Run the reference-matching experiment to prepare the local gallery."}
        data = json.loads(self.path.read_text())
        return {"available": True, "engine": data["engine"], "references": len(data["entries"]),
                "threshold": data["threshold"], "scope": data["scope"], "evaluation": data["evaluation"]}

    def compare(self, data, rectangle=None, *, contact_scan=False, reference_length_px=None,
                reference_length_mm=None, nominal_ppi=None):
        if hasattr(data, "read"):
            data.seek(0); content = data.read()
        else: content = data
        image = load_image(content)
        input_sha = hashlib.sha256(content).hexdigest()
        full = rectangle is None
        crop = Crop(image.width / 2, image.height / 2, image.width, image.height, 0)
        if rectangle is not None:
            try: crop = validate_crop(Crop(*map(float, rectangle.split(","))), image.size)
            except (ValueError, TypeError) as exc: raise ValueError("Provide crop center, width, height and rotation") from exc
            full = (abs(crop.x - image.width / 2) < .01 and abs(crop.y - image.height / 2) < .01
                    and abs(crop.width - image.width) < .01 and abs(crop.height - image.height) < .01 and crop.angle == 0)
        raster = image if full and max(image.size) <= 1200 else crop.raster(image)
        factor = raster.width / crop.width
        ppi, method = None, None
        if (reference_length_px is None) != (reference_length_mm is None):
            raise ValueError("Provide both reference line lengths")
        if reference_length_px is not None:
            scale = ScaleEstimate.from_reference_line(reference_length_px, reference_length_mm)
            ppi, method = scale.pixels_per_mm * 25.4, "reference_line"
        elif contact_scan:
            ppi, method = scan_ppi(image), "scan_metadata"
        elif nominal_ppi is not None:
            if not isfinite(nominal_ppi) or not 100 <= nominal_ppi <= 2000:
                raise ValueError("Nominal scale must be 100-2000 PPI")
            ppi, method = nominal_ppi, "nominal_ridge_scale"
        base = {"engine": VERSION, "input_sha256": input_sha, "processing": "Unenhanced source pixels",
                "source_ppi": ppi, "scale_method": method,
                "source_crop": {"x": crop.x, "y": crop.y, "width": crop.width, "height": crop.height, "angle": crop.angle},
                "candidates": [], "verdict": "inconclusive"}
        if ppi is None:
            return {**base, "status": "needs_scale", "reason": "A matching scale is required. Calibrate the photo or select an optical reference with DPI metadata."}
        with self._lock:
            gallery = self._load()
            if gallery is None:
                return {**base, "status": "gallery_unavailable", "reason": self.status()["reason"]}
            template = self.engine.extract(raster, ppi * factor)
            base.update(minutiae=template["minutiae"], threshold=gallery["threshold"], gallery_size=len(gallery["entries"]))
            if not template["minutiae"]:
                return {**base, "status": "insufficient_material", "verdict": "insufficient_material", "reason": "The matcher found no minutiae in this crop."}
            scores = self.engine.scores(template["template"])
            entries = {row["id"]: row for row in gallery["entries"]}
            input_pixels = pixel_digest(image)
            excluded = [key for key, row in entries.items() if row["sha256"] == input_sha or self._pixels[key] == input_pixels]
            candidates = [{"reference": entries[key]["sample"], "subject": entries[key]["subject"],
                           "finger": entries[key]["finger"], "score": score}
                          for key, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])) if key not in excluded]
            valid_domain = contact_scan and full and method == "scan_metadata" and not excluded
            above = bool(candidates and candidates[0]["score"] >= gallery["threshold"])
            verdict = "reference_candidate" if valid_domain and above else "inconclusive"
            reason = ("Reference candidate above the validation-selected threshold in the controlled optical protocol. Human review is required."
                      if verdict == "reference_candidate" else
                      "No reference above the optical threshold; this does not prove the finger is unusable or absent."
                      if valid_domain else
                      "Diagnostic comparison only: the threshold was evaluated on whole optical scans, not partial or ordinary photo crops."
                      )
            return {**base, "status": "compared", "verdict": verdict, "reason": reason,
                    "threshold_applicable": valid_domain, "above_optical_threshold": above,
                    "self_references_excluded": len(excluded), "candidates": candidates[:3],
                    "scope": gallery["scope"]}

    def close(self): self.engine.close()
