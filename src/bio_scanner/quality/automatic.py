"""Choose a displayed result from the source and source-referenced enhancements."""
from math import isfinite

from bio_scanner.quality.usefulness import MIN_SOURCE_SUPPORT


def best_processing(result):
    study = result.get("enhancement_study") or {}
    source = study.get("source_nfiq2") or result.get("nfiq2") or {}
    quality = result.get("texture", {}).get("spectral_quality", {})
    support = quality.get("supported_area_fraction", 0.)
    source_supported = quality.get("status") == "supported" and support >= MIN_SOURCE_SUPPORT
    choices = [{"id": "raw", "label": "Unenhanced", "nfiq2": source}]
    choices.extend(method for method in study.get("methods", [])
                   if method.get("status") == "ready" and method.get("preview")
                   and method.get("scale_kind") == "same-scale"
                   and method.get("selection_eligible") is True)
    scored = [method for method in choices
              if source_supported and method["nfiq2"].get("status") == "scored"
              and isinstance(method["nfiq2"].get("score"), (int, float))
              and isfinite(method["nfiq2"]["score"]) and 0 <= method["nfiq2"]["score"] <= 100]
    best = max(scored, key=lambda method: method["nfiq2"]["score"], default=choices[0])
    return {"method_id": best["id"], "method": best["label"],
            "score": best["nfiq2"].get("score") if best in scored else None,
            "scale_method": best["nfiq2"].get("scale_method"),
            "source_support": support,
            "source_supported": source_supported,
            "diagnostic_score": source.get("score") if source.get("status") == "scored" else None,
            "eligible_methods": len(scored),
            "reason": "Original detail is insufficient to validate a fingerprint quality score; showing the original." if not source_supported else
                      "Highest score among eligible original/source-window-checked results." if scored else
                      "No eligible variant received a quality score; showing the original."}
