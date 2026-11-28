"""Drive the real scanner UI. No detection, enhancement or score selection lives here."""
import os
import hashlib
from pathlib import Path
import time


def analyze_page(page, path: Path, profile="balanced", *, timeout_ms=600000):
    started = time.monotonic()
    parts = path.parts
    relative = '/'.join(parts[parts.index('data') + 1:]) if 'data' in parts else None
    controlled = relative and relative.split('/')[0] in {'fingerprint-reference', 'fingerprint-reference-full', 'lighting', 'variants'}
    page.goto(os.environ.get("BIO_SCANNER_URL", "http://127.0.0.1:8000") + ("/controlled" if controlled else "/") + "?upload=1")
    page.wait_for_function("typeof catalog !== 'undefined' && Object.keys(catalog).length > 0")
    page.select_option("#profile", profile)
    match = page.evaluate("""relative => {
      for (const [key, dataset] of Object.entries(catalog)) {
        const sample = dataset.samples.find(s => `${s.source_dataset || key}/${s.file}` === relative);
        if (sample) return {dataset:key, sample:sample.id};
      }
    }""", relative)
    if match:
        page.evaluate("m => {dataset.value=m.dataset;selectDataset(m.sample);}", match)
    else:
        page.set_input_files("#photo", str(path))
    page.wait_for_function("result && ['complete','partial'].includes(automaticPhotoResult().state)", timeout=timeout_ms)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    browser_digest = page.evaluate("async () => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()))).map(b=>b.toString(16).padStart(2,'0')).join('')")
    if browser_digest != digest:
        raise RuntimeError("UI loaded different source bytes")
    ui = page.evaluate("JSON.parse(JSON.stringify(automaticPhotoResult()))")
    if ui["failed"]:
        raise RuntimeError(f"UI reported {ui['failed']} failed crop searches")
    # This is precisely the value included by the UI's Download JSON button.
    best = ui.get("best_result") or {}
    group = ui["review_group"]
    priority = {"review_first": 0, "possible_detail": 1, "weak_candidate": 2, "nothing_found": 3}[group]
    polygon = [[p['x'], p['y']] for p in (ui.get('source_crop') or {}).get('polygon', [])]
    selected = {"score": best.get("score"), "score_method": best.get("method"),
                "source_support": best.get("source_support"), "label": ui.get("label"),
                "source_polygon": polygon,
                "geometry_eligible": ui["geometry_eligible"]}
    reason = page.locator("#automatic-search-best").inner_text()
    return {"status": "analyzed", "ui_result": ui, "input_sha256": digest, "analysis_path": "actual-scanner-ui",
            "scoring_policy_version": 2, "hands": ui['hands'], "fingertip_regions": ui['fingertip_regions'],
            "scored_regions": sum((c.get('best_result') or {}).get('score') is not None for c in ui['candidates']),
            "image": page.evaluate("result.image"),
            "best": ({"score": best['score'], "method": best['method'], "region": ui['label'],
                      "stage": "UI final result", "ridge_support": best['source_support'],
                      "ridges_detected": best['source_supported'], "minutiae": None,
                      "source_polygon": selected['source_polygon']} if best.get('score') is not None else None),
            "usefulness": {"group": group, "priority": priority, "reason": reason,
                           "candidate": selected, "rule_version": 1},
            "seconds": {"total": round(time.monotonic() - started, 2)}}


def analyze_photo(path: Path, profile="balanced", rotate_on_miss=True):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("BIO_SCANNER_CHROMIUM", "/usr/bin/chromium"),
                                             headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        try:
            return analyze_page(browser.new_page(), path, profile)
        finally:
            browser.close()
