import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bio_scanner.app.web import scanner_page


class PageAssetTests(unittest.TestCase):
    def test_page_is_uncached_and_browser_assets_are_versioned(self):
        response = scanner_page()
        self.assertEqual(response.headers["cache-control"], "no-store")
        assets = re.findall(r'"(/static/[^" ]+\.(?:css|js)\?v=[a-f0-9]{16})"', response.body.decode())
        self.assertEqual({url.split("?")[0] for url in assets}, {
            "/static/scanner.css", "/static/usefulness.js", "/static/reference.js",
            "/static/scanner.js", "/static/collection.js",
        })

    def test_changed_asset_gets_a_new_url_even_when_its_timestamp_is_unchanged(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text('<link href="/static/scanner.css"><script src="/static/scanner.js"></script>')
            style = root / "scanner.css"
            style.write_text('body { color: red; }')
            (root / "scanner.js").write_text('console.log("current")')
            with patch("bio_scanner.app.web.STATIC", root):
                before = scanner_page().body
                timestamp = style.stat()
                style.write_text('body { color: tan; }')  # Same byte length as the previous version.
                import os
                os.utime(style, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
                after = scanner_page().body
            self.assertNotEqual(before, after)
            script = rb'/static/scanner.js\?v=[a-f0-9]{16}'
            self.assertEqual(re.search(script, before).group(), re.search(script, after).group())


if __name__ == "__main__":
    unittest.main()
