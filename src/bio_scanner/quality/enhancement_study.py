"""Bounded, source-referenced enhancement comparison for a selected crop."""

from math import degrees

import cv2
import numpy as np
from PIL import Image

from bio_scanner.quality.enhancement import (
    bilateral_denoise, clahe, enhancement_model_path, fourier_lowpass, fsrcnn_upscale,
    gabor_orientation_bank, global_equalization, histogram_stretch, hong_phase_mask,
    lanczos_upscale, lighting_stages, median_denoise, morphological_contrast,
    nonlocal_means_denoise, rat_threshold, ridge_frequency_bandpass, ridge_guided_preview, ridge_local_contrast,
    unsharp_mask, wavelet_denoise,
)
from bio_scanner.quality.nfiq2 import score as score_nfiq2
from bio_scanner.core.regions import encode_preview
from bio_scanner.quality.spectral import assess, axial_delta, measure, concurrence, area_coverage
from bio_scanner.quality.usefulness import MIN_SOURCE_SUPPORT


MAX_ANALYSIS_SIDE = 768
SCORING_POLICY_VERSION = 2
_METHOD_DETAILS = {
    "lighting-stack": ("Existing lighting correction", "Current pipeline"),
    "lighting-before-sharpen": ("Lighting correction before sharpening", "Shading correction, bilateral smoothing and CLAHE"),
    "sharpen-then-ridge": ("Sharpen before ridge-scale contrast", "Unsharp mask followed by source-guided local contrast"),
    "ridge-local-contrast": ("Ridge-scale local contrast", "Local luminance normalization with bounded gain"),
    "histogram-stretch": ("Histogram stretch", "BIO_03 · slide 36"),
    "global-equalization": ("Global histogram equalization", "BIO_02 · slide 48"),
    "clahe-gentle": ("CLAHE · gentle", "BIO_02 · slide 50"),
    "clahe-standard": ("CLAHE · standard", "BIO_02 · slide 50"),
    "clahe-strong": ("CLAHE · strong", "BIO_02 · slide 51"),
    "morphological-contrast": ("Top-hat / black-hat", "BIO_02 · slide 46"),
    "median-denoise": ("Median denoise · 3×3", "BIO_02 · slide 54"),
    "bilateral-denoise": ("Bilateral denoise", "BIO_02 · slide 55"),
    "wavelet-denoise": ("Haar wavelet soft-threshold", "BIO_02 · slides 61–62"),
    "gabor-bank": ("Gabor orientation bank", "BIO_03 · slides 37–38; BIO_02 · slides 68–72"),
    "gabor-source": ("Source-guided Gabor", "BIO_03 · slides 37–38"),
    "fft-ideal-lowpass": ("FFT ideal low-pass · control", "BIO_03 · slide 40"),
    "fft-butterworth-lowpass": ("FFT Butterworth low-pass · control", "BIO_03 · slide 41"),
    "ridge-bandpass": ("FFT ridge-frequency band-pass", "Additional frequency-domain method"),
    "hong-phase-mask": ("Hong-style paired-phase mask · prototype", "BIO_03 · slides 42–44"),
    "rat-threshold": ("RAT regional binarization", "BIO_03 · slide 45"),
    "nonlocal-means": ("Non-local means denoise", "Additional denoising method"),
    "unsharp-mask": ("Unsharp mask", "Additional sharpening control"),
    "lanczos-upscale": ("Lanczos resize · 2× control", "Resampling baseline; no new detail"),
    "fsrcnn-upscale": ("FSRCNN super-resolution · 2×", "OpenCV FSRCNN x2 model; synthetic detail"),
}


def _candidate_ridge(quality: dict) -> tuple[float, float] | None:
    for patch in quality.get("patches", []):
        ridge = patch.get("ridge")
        if patch.get("status") == "supported" and ridge:
            normal_angle = np.deg2rad((ridge["direction_deg"] - 90) % 180)
            return float(normal_angle), float(ridge["period_px"])
    return None


def _iter_variants(pixels: np.ndarray, ridge: tuple[float, float] | None, median_period: float | None = None):
    lighting = lighting_stages(pixels)
    sharpened = unsharp_mask(pixels)
    yield "lighting-stack", lighting["lighting_stack"], "same-scale"
    yield "lighting-before-sharpen", lighting["local_contrast"], "same-scale"
    if ridge:
        period = median_period or ridge[1]
        yield "ridge-local-contrast", ridge_local_contrast(pixels, period), "same-scale"
        yield "sharpen-then-ridge", ridge_local_contrast(sharpened, period), "same-scale"
    else:
        yield "ridge-local-contrast", None, "needs-source-ridge"
        yield "sharpen-then-ridge", None, "needs-source-ridge"
    yield "histogram-stretch", histogram_stretch(pixels), "same-scale"
    yield "global-equalization", global_equalization(pixels), "same-scale"
    yield "clahe-gentle", clahe(pixels, 1.0, 4), "same-scale"
    yield "clahe-standard", clahe(pixels, 2.0, 8), "same-scale"
    yield "clahe-strong", clahe(pixels, 8.0, 16), "same-scale"
    yield "morphological-contrast", morphological_contrast(pixels, ridge[1] if ridge else None), "same-scale"
    yield "median-denoise", median_denoise(pixels), "same-scale"
    yield "bilateral-denoise", bilateral_denoise(pixels), "same-scale"
    yield "wavelet-denoise", wavelet_denoise(pixels), "same-scale"
    yield "gabor-bank", gabor_orientation_bank(pixels), "same-scale"
    if ridge:
        angle, period = ridge
        yield "gabor-source", ridge_guided_preview(pixels, angle, period), "same-scale"
        yield "ridge-bandpass", ridge_frequency_bandpass(pixels, 1 / period), "same-scale"
        yield "hong-phase-mask", hong_phase_mask(pixels, angle, period), "same-scale"
    else:
        for name in ("gabor-source", "ridge-bandpass", "hong-phase-mask"):
            yield name, None, "needs-source-ridge"
    yield "fft-ideal-lowpass", fourier_lowpass(pixels, .18), "same-scale"
    yield "fft-butterworth-lowpass", fourier_lowpass(pixels, .18, order=2), "same-scale"
    yield "rat-threshold", rat_threshold(pixels), "same-scale"
    yield "nonlocal-means", nonlocal_means_denoise(pixels), "same-scale"
    yield "unsharp-mask", sharpened, "same-scale"
    yield "lanczos-upscale", lanczos_upscale(pixels), "resampled"
    model_path = enhancement_model_path()
    if model_path.is_file():
        yield "fsrcnn-upscale", fsrcnn_upscale(pixels, model_path), "super-resolution"
    else:
        yield "fsrcnn-upscale", None, "model-unavailable"


def _band_signal(pixels: np.ndarray) -> np.ndarray:
    gray = pixels.astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), .75) - cv2.GaussianBlur(gray, (0, 0), 5)


def _window_comparison(pixels: np.ndarray, source_quality: dict) -> dict:
    """Use the full fixed source grid, including rejected windows as controls."""
    rows = []
    windows = source_quality.pop("_windows", None)
    if windows is None:
        windows = assess(pixels, (0, 0), None, None, None, details=False, keep_windows=True).pop("_windows")
    for values in windows:
        x, y, size = values["x"], values["y"], values["size"]
        status = ("faint" if values["faint"] else "supported") if values.get("supported") else (
            "candidate" if values["passed"] else "unconfirmed")
        patch = {"x": x, "y": y, "size_px": size, "status": status}
        rows.append((patch, pixels[y:y + size, x:x + size], values))
    return {"rows": rows}


def _compare_variant(pixels: np.ndarray, reference: dict) -> dict:
    metrics, changed_windows = [], []
    supported = references = matched = newly_periodic = 0
    for patch, source_window, source_measurement in reference["rows"]:
        size, x, y = patch["size_px"], patch["x"], patch["y"]
        if x + size > pixels.shape[1] or y + size > pixels.shape[0]:
            continue
        changed_window = pixels[y:y + size, x:x + size]
        changed = measure(changed_window.astype(np.float32))
        known_pattern = patch.get("status") in ("supported", "faint")
        changed.update(x=x, y=y, size=size, known_source=known_pattern)
        changed_windows.append(changed)
        source_frequency, changed_frequency = source_measurement["frequency"], changed["frequency"]
        correlation = ratio = direction_delta = None
        if source_frequency and changed_frequency:
            first = _band_signal(source_window).ravel()
            second = _band_signal(changed_window).ravel()
            norm = np.linalg.norm(first) * np.linalg.norm(second)
            correlation = float(np.dot(first, second) / norm) if norm > 1e-8 else 0.
            ratio = changed_frequency / source_frequency
            direction_delta = degrees(axial_delta(source_measurement["angle"], changed["angle"]))
        waveform_match = bool(changed["passed"] and correlation is not None and correlation >= .6
                         and ratio is not None and .8 <= ratio <= 1.25
                         and direction_delta is not None and direction_delta <= 22)
        if known_pattern:
            references += 1
            supported += patch["status"] == "supported"
            matched += waveform_match
        if not known_pattern and changed["passed"]:
            newly_periodic += 1
        changed["matches_source_waveform"] = waveform_match
        metrics.append({"x": x, "y": y, "size_px": size, "source_status": patch["status"],
                        "output_status": "supported" if changed["passed"] else "candidate" if changed["frequency"] else "unconfirmed",
                        "preserves_source_pattern": waveform_match if known_pattern else None,
                        "matches_source_waveform": waveform_match,
                        "band_correlation": round(correlation, 3) if correlation is not None else None,
                        "frequency_ratio": round(ratio, 3) if ratio is not None else None,
                        "direction_delta_deg": round(direction_delta, 1) if direction_delta is not None else None})
    concurrence([window for window in changed_windows if window["passed"]])
    newly_corroborated = sum(bool(window.get("supported")) and not window["known_source"] for window in changed_windows)
    unmatched_corroborated = sum(bool(window.get("supported")) and not window["known_source"]
                                 and not window["matches_source_waveform"] for window in changed_windows)
    def covered(windows):
        return area_coverage(windows, [], pixels.shape, None, details=False)[1]

    source_windows = [values for _, _, values in reference["rows"]]
    source_area = covered(source_windows)
    retained = covered([{**values, "coverage_anchor": bool(values.get("coverage_anchor")) and metric["matches_source_waveform"]}
                        for (_, _, values), metric in zip(reference["rows"], metrics)])
    unmatched_area = covered([{**window, "coverage_anchor": bool(window.get("coverage_anchor"))
                              and not window["known_source"] and not window["matches_source_waveform"]}
                             for window in changed_windows])
    lost_area = max(0., source_area - retained)
    source_dominates = retained > lost_area and retained > unmatched_area
    if references and matched == references and not unmatched_corroborated:
        preservation = "source-consistent"
    elif source_dominates:
        preservation = "source-dominated"
    elif unmatched_corroborated:
        preservation = "possible-new-structure"
    elif references:
        preservation = "source-consistent" if matched == references else "partial" if matched else "not-preserved"
    else:
        preservation = "possible-new-structure" if newly_periodic else "no-source-reference"
    return {"windows": metrics, "compared_windows": len(metrics), "comparison_scope": "full-source-grid",
            "source_reference_windows": references, "source_supported_windows": supported,
            "matched_source_windows": matched, "newly_periodic_windows": newly_periodic,
            "newly_corroborated_windows": newly_corroborated,
            "unmatched_corroborated_windows": unmatched_corroborated,
            "source_supported_area_fraction": source_area, "retained_source_area_fraction": retained,
            "lost_source_area_fraction": round(lost_area, 4), "unmatched_output_area_fraction": unmatched_area,
            "preservation": preservation}


def _nfiq_scale(baseline: dict, source_ppi: float | None, scale_method: str | None) -> tuple[float | None, str | None]:
    if baseline.get("scale_method") == "ridge_spacing":
        return baseline.get("implied_source_ppi"), "ridge_spacing"
    if baseline.get("status") in ("scored", "rejected") and source_ppi:
        return source_ppi, scale_method
    return None, None


def run_enhancement_study(
    image: Image.Image, baseline_nfiq: dict, source_ppi: float | None, scale_method: str | None,
) -> dict:
    """Run a finite, sequential set of previews and compare fixed source windows."""
    native_size = image.size
    scale = min(1., MAX_ANALYSIS_SIDE / max(native_size))
    analysis_image = image.convert("L")
    if scale < 1:
        size = (max(1, round(native_size[0] * scale)), max(1, round(native_size[1] * scale)))
        analysis_image = analysis_image.resize(size, Image.Resampling.LANCZOS)
    gray = np.ascontiguousarray(np.asarray(analysis_image), dtype=np.uint8)
    source_quality = assess(gray, (0, 0), None, None, None, details=False, keep_windows=True)
    reference = _window_comparison(gray, source_quality)
    ridge = _candidate_ridge(source_quality)
    enhancement_ppi, enhancement_scale_method = _nfiq_scale(
        baseline_nfiq, source_ppi, scale_method,
    )
    capture = baseline_nfiq.get("capture", "photo")
    comparison_baseline = baseline_nfiq
    if scale < 1 and enhancement_ppi is not None:
        comparison_baseline = score_nfiq2(analysis_image, enhancement_ppi, enhancement_scale_method,
                                          capture=capture, native_size=native_size)

    methods = []
    for name, pixels, scale_kind in _iter_variants(gray, ridge, source_quality.get("supported_spacing_px", {}).get("median")):
        title, citation = _METHOD_DETAILS[name]
        if pixels is None:
            state = "unavailable" if scale_kind == "model-unavailable" else "not-applicable"
            reason = (
                f"FSRCNN model not installed at {enhancement_model_path()}."
                if scale_kind == "model-unavailable"
                else "No supported ridge orientation and spacing in the selected source crop."
            )
            methods.append({
                "id": name, "label": title, "source": citation, "status": state,
                "reason": reason, "scale_kind": scale_kind,
            })
            continue

        preview = encode_preview(Image.fromarray(pixels), lossless=True, max_side=512)
        record = {
            "id": name, "label": title, "source": citation, "status": "ready",
            "preview": preview, "scale_kind": scale_kind,
        }
        if scale_kind == "same-scale":
            record["comparison"] = _compare_variant(pixels, reference)
        else:
            record["comparison"] = {
                "preservation": "not-comparable",
                "reason": "The output pixel grid differs; interpolated or generated samples are not source-scale evidence.",
            }
        if scale_kind == "same-scale":
            cached = {"lighting-stack": "lighting_corrected", "ridge-local-contrast": "local_contrast"}.get(name)
            if scale == 1 and cached and baseline_nfiq.get(cached):
                record["nfiq2"] = baseline_nfiq[cached]
            elif ridge is None and not (enhancement_scale_method == "mediapipe_world_landmarks"
                                        and name in ("lighting-stack", "histogram-stretch")):
                record["nfiq2"] = {
                    "status": "not-scored", "reason": "No corroborated ridge spacing in the source crop.",
                }
            elif enhancement_ppi is None:
                record["nfiq2"] = {"status": "not-scored", "reason": "No valid source scale was available."}
            else:
                record["nfiq2"] = score_nfiq2(
                    Image.fromarray(pixels), enhancement_ppi, enhancement_scale_method, capture=capture, native_size=native_size,
                )
        elif scale_kind in ("resampled", "super-resolution"):
            record["nfiq2"] = {
                "status": "not-comparable",
                "reason": "Resampling or generated pixels cannot establish a physical fingerprint scale.",
            }
        else:
            raise ValueError(f"Unknown enhancement scale kind: {scale_kind}")
        source_supported = source_quality["status"] == "supported" and source_quality["supported_area_fraction"] >= MIN_SOURCE_SUPPORT
        record["selection_eligible"] = bool(source_supported and record["comparison"].get("preservation") in ("source-consistent", "source-dominated")
                                             and scale_kind == "same-scale")
        record["selection_reason"] = (
            "Source support is too sparse to validate processed fingerprint detail." if not source_supported else
            "Retained source detail outweighs changed and unverified areas; remaining structure is unconfirmed." if record["comparison"].get("preservation") == "source-dominated" else
            "The output adds repeated structure not confirmed in the source." if record["comparison"].get("unmatched_corroborated_windows") else
            "Not all source reference windows retain their pattern." if record["comparison"].get("preservation") != "source-consistent" else
            "Full source-window check passed; fingerprint identity is not established.")
        methods.append(record)

    return {
        "scoring_policy_version": SCORING_POLICY_VERSION,
        "analysis_size_px": list(gray.shape[::-1]),
        "native_size_px": list(native_size),
        "analysis_scale": round(scale, 5),
        "source_quality": source_quality,
        "source_nfiq2": comparison_baseline,
        "method_count": len(methods),
        "methods": methods,
        "warning": (
            "Processing can make a pattern easier to see but cannot recover information absent from the source. "
            "New periodic responses are flagged as possible artifacts, not recovered fingerprint evidence."
        ),
    }
