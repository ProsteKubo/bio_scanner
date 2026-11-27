# Local review workflow

The user tests the running container at http://127.0.0.1:8000/.

After changing application code or browser assets, always rebuild the image and restart `bio-scanner-review` on port 8000 before handing the work back. Verify that the running image matches the current source and that the updated page responds. Preserve the mounted datasets and saved ranking output. Port 8001, when exposed, must point to the same running app as port 8000.

For UI changes, run `tests/browser_ui.cjs` against that rebuilt app. Check repeated ordinary refreshes, stale-asset handling, real analysis rendering, and desktop/mobile image bounds. HTTP status checks alone are insufficient.
