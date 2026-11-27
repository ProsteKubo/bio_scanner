"""Explain fingerprint review priority from measured source evidence.

These are transparent triage rules, not identity decisions or probabilities.
They deliberately keep source support separate from NFIQ and export eligibility.
"""

from math import isfinite


RULE_VERSION = 1
MIN_SOURCE_SUPPORT = .05  # Existing collection threshold; still needs human-label validation.
GROUPS = {
    "review_first": (0, "Review first"),
    "possible_detail": (1, "Possible detail"),
    "weak_candidate": (2, "Weak candidate"),
    "nothing_found": (3, "No promising pad found"),
    "not_assessed": (4, "Assessment incomplete"),
    "analysis_failed": (5, "Could not analyze"),
}
LIMIT = "Review aid only. Identification usefulness has not been validated against matching or expert decisions."
HARD_GEOMETRY = {
    "outside_analysis_area", "tips_overlap", "other_hand_overlap", "folded_or_bent_finger",
    "pad_points_away", "thumb_pad_orientation_unverified", "small_fingertip",
}


def scored_variants(nfiq):
    """Score zero is valid. An engine failure contributes no numeric score."""
    for name, value in (("Unenhanced", nfiq), ("Lighting corrected", nfiq.get("lighting_corrected", {})),
                        ("Ridge-scale local contrast", nfiq.get("local_contrast", {}))):
        score = value.get("score")
        if value.get("status") == "scored" and isinstance(score, (int, float)) and isfinite(score):
            yield {"score": score, "method": name, "scale_method": value.get("scale_method")}


def candidate(region, label, *, key=None, quality=None, scores=None, polygon=None, **location):
    """Keep only the measurements needed to explain a single source crop."""
    quality = quality if quality is not None else (
        region.get("source_quality") or region.get("texture", {}).get("spectral_quality", {})
    )
    scores = list(scored_variants(region.get("nfiq2") or {})) if scores is None else scores
    usable_scores = [r for r in scores if r.get("counts", True)
                     and isinstance(r.get("score"), (int, float)) and isfinite(r["score"])
                     and 0 <= r["score"] <= 100]
    best = max(usable_scores, key=lambda r: r["score"], default={})
    area = region.get("quality_area", region)
    polygon = polygon if polygon is not None else region.get("polygon")
    polygon = [[float(p["x"]), float(p["y"])] if isinstance(p, dict) else list(p) for p in polygon] if polygon else None
    return {
        "key": key or label, "label": label, **location,
        "location": region.get("location", "estimated"), "screening": region.get("status"),
        "screening_reasons": list(region.get("reasons", [])),
        "width_px": area.get("width_px"), "height_px": area.get("height_px"),
        "source_measured": quality.get("status") is not None,
        "source_status": quality.get("status"),
        "source_support": quality.get("supported_area_fraction", 0.),
        "corroborated_windows": quality.get("corroborated_windows", 0),
        "score": best.get("score"), "score_method": best.get("method"),
        "scale_method": best.get("scale_method") or quality.get("scale_method"),
        "nfiq_status": (region.get("nfiq2") or {}).get("status", "not_requested"),
        "source_polygon": polygon,
        "export_eligible": region.get("status") == "extracted" and bool(region.get("normalization")),
    }


def assess_candidate(value):
    value = dict(value)
    reasons = set(value.get("screening_reasons", []))
    support = value.get("source_support") or 0.
    supported = (value.get("source_status") == "supported" and support >= MIN_SOURCE_SUPPORT
                 and value.get("corroborated_windows", 0) > 0)
    outlined = value.get("location") == "outlined"
    width, height = value.get("width_px"), value.get("height_px")
    enough_pixels = width is not None and height is not None and min(width, height) >= 24
    geometry_eligible = outlined and enough_pixels and not reasons & HARD_GEOMETRY and "back_of_hand" not in reasons
    limitations = []
    if "partial_surface_unverified" in reasons or "pad_surface_uncertain" in reasons:
        limitations.append("The finger pad side is uncertain; check the original photo.")
    if "finger_shape_unverified" in reasons or not outlined:
        limitations.append("The finger outline has not been confirmed.")
    if value.get("scale_method") != "reference_line":
        limitations.append("Physical scale is uncalibrated; the photo quality score is experimental.")
    if reasons & HARD_GEOMETRY:
        limitations.append("Size, pose, overlap or clipping checks did not all pass.")
    if not value.get("export_eligible"):
        limitations.append("This recommendation does not make the crop eligible for fingerprint export.")

    if "back_of_hand" in reasons:
        group, reason = "nothing_found", "The hand was classified as back-of-hand, so this pad was not accepted."
    elif supported:
        if geometry_eligible and value.get("score") is not None:
            group, reason = "review_first", "Repeated detail is present in the original crop, its outline is located, and quality scoring succeeded."
        else:
            group = "possible_detail"
            reason = ("Repeated detail is present in the original crop, but no quality score is available."
                      if value.get("score") is None else
                      "Repeated detail is present, but the pad geometry still needs a person to check it.")
    elif not value.get("source_measured") and outlined:
        group, reason = "not_assessed", "A crop was located, but source-detail measurement has not been completed."
    else:
        group = "weak_candidate"
        reason = ("Quality scoring succeeded, but the original crop has too little corroborated detail."
                  if value.get("score") is not None else
                  "A possible finger was found, but convincing repeated detail was not measured in its original pixels.")
    value.update(geometry_eligible=bool(geometry_eligible), group=group, priority=GROUPS[group][0], label_group=GROUPS[group][1],
                 reason=reason, limitations=limitations)
    return value


def candidate_order(value):
    score = value.get("score")
    return (value["priority"], -(score if score is not None else -1),
            -(value.get("source_support") or 0), value.get("key", ""))


def summarize(candidates, *, complete=True, scope="photo", failed=False):
    assessed = sorted((assess_candidate(c) for c in candidates), key=candidate_order)
    best = assessed[0] if assessed else None
    if failed:
        group, reason = "analysis_failed", "Analysis did not finish. This photo must not be treated as a negative result."
    elif not complete:
        group, reason = "not_assessed", "Run the source-detail and quality analysis before assigning a review priority."
    elif best:
        group, reason = best["group"], best["reason"]
    else:
        group, reason = "nothing_found", "No promising finger pad was found by this run. A detection miss is still possible."
    return {
        "rule_version": RULE_VERSION, "scope": scope, "group": group, "label": GROUPS[group][1],
        "priority": GROUPS[group][0], "reason": reason, "candidate": best,
        "candidate_count": len(assessed),
        "groups": {name: sum(c["group"] == name for c in assessed) for name in GROUPS},
        "limit": LIMIT, "minimum_source_support": MIN_SOURCE_SUPPORT,
    }


def photo_candidates(result):
    for hand_index, hand in enumerate(result.get("hands", [])):
        for region_index, region in enumerate(hand.get("regions", [])):
            if region.get("kind") == "fingertip":
                yield candidate(region, f"Hand {hand_index + 1} · {region['name']}",
                                key=f"hand:{hand_index}:{region_index}",
                                hand_index=hand_index, region_index=region_index)
    for index, region in enumerate(result.get("partial_fingertips", [])):
        yield candidate(region, region["name"], key=f"partial:{index}", partial_index=index)


def selection(result):
    """A manual selection measures texture; it does not verify a finger outline."""
    area = result["analysis_area"]
    region = {"location": "estimated", "status": "review", "width_px": area["width"],
              "height_px": area["height"], "reasons": ["finger_shape_unverified"],
              "texture": result["texture"], "nfiq2": result["nfiq2"]}
    best = result.get("best_result")
    scores = list(scored_variants(result["nfiq2"])) if best is None else []
    if best and best.get("score") is not None:
        scores.append({"score": best["score"], "method": best["method"], "scale_method": best.get("scale_method")})
    return summarize([candidate(region, "Selected area", scores=scores)], scope="selection")


def record_assessment(record):
    """Read new batch evidence; keep legacy scored outputs inspectable too."""
    if record.get("review_candidates") is not None:
        return summarize(record["review_candidates"], failed=record.get("status") != "analyzed")
    if record.get("usefulness"):
        return record["usefulness"]
    if record.get("status") != "analyzed":
        return summarize([], failed=True)
    best = record.get("best")
    if best:
        # Old records lack full geometry checks; avoid retroactively certifying their crop.
        legacy = {"key": "legacy", "label": best.get("region", "Saved crop"), "location": "estimated",
                  "source_measured": True, "source_status": "supported" if best.get("ridges_detected") else "unconfirmed",
                  "source_support": best.get("ridge_support", 0), "corroborated_windows": 1,
                  "score": best.get("score"), "scale_method": best.get("scale_method"),
                  "source_polygon": best.get("source_polygon"), "screening_reasons": ["finger_shape_unverified"]}
        assessment = summarize([legacy])
        assessment["legacy"] = True
        return assessment
    return summarize([], complete=not record.get("fingertip_regions"))
