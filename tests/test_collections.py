"""Selection boundaries for collection jobs; image quality is checked on real photos."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from bio_scanner.app.collections import RankingDemo
from bio_scanner.app.web import create_app


class CollectionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.photos = []
        for name, split, group in (("a", "holdout", "large"), ("b", "development", "large"),
                                   ("c", "holdout", "small"), ("d", "holdout", "large")):
            path = self.data / "smoke" / (name + ".jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"selection fixture")
            self.photos.append(dict(id=name, file=path.name, split=split, group=group))
        self.env = patch.dict(os.environ, {"BIO_SCANNER_DATA": str(self.data),
                                          "BIO_SCANNER_RANKING_OUTPUT": str(self.root / "output")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = create_app(detector=object())
        self.app.state.samples = {"smoke": {s["id"]: s for s in self.photos}, "pad-audit": {}}
        self.request = SimpleNamespace(app=self.app)

    def endpoint(self, path):
        return next(r.endpoint for r in self.app.routes if r.path == path and "GET" in r.methods)

    def test_filter_and_limit_apply_before_ranking_and_do_not_mix_saved_results(self):
        status = self.endpoint("/api/collection")
        self.assertEqual(status(self.request, "smoke", "holdout:large", 0)["total"], 2)
        self.assertEqual(status(self.request, "smoke", "holdout:large", 1)["total"], 1)
        self.assertEqual(status(self.request, "smoke", "development:large", 0)["total"], 1)
        self.assertEqual(status(self.request, "smoke", "missing", 0)["total"], 0)
        self.assertEqual(status(self.request, "pad-audit", "", 0)["total"], 0)
        self.assertFalse((self.root / "output").exists(), "Read requests must never start work or create output")

    def test_every_offered_dataset_is_rankable_and_unknown_names_are_rejected(self):
        status = self.endpoint("/api/collection")
        for dataset in ("coco-hand", "lighting", "fingerprint-reference"):
            path = self.data / dataset / "sample.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"selection fixture")
            self.app.state.samples[dataset] = {"sample": {"id": "sample", "file": path.name}}
            with self.subTest(dataset=dataset):
                current = status(self.request, dataset, "", 0)
                self.assertEqual(current["dataset"], dataset)
                self.assertEqual(current["total"], 1)
        with self.assertRaises(HTTPException) as error:
            status(self.request, "unknown", "", 0)
        self.assertEqual(error.exception.status_code, 404)

    def test_general_routes_require_the_current_dataset_instead_of_defaulting_to_demo(self):
        schema = self.app.openapi()
        for path, method in (("/api/collection", "get"), ("/api/collection", "post"),
                             ("/api/collection", "delete"), ("/api/collection/review.csv", "get")):
            parameter = next(p for p in schema["paths"][path][method]["parameters"] if p["name"] == "dataset")
            self.assertTrue(parameter["required"])
            self.assertNotIn("default", parameter["schema"])

    def test_job_manifest_contains_exact_originals_and_links_keep_dataset(self):
        selected = [self.photos[0], self.photos[3]]
        job = RankingDemo(self.data, self.root / "output", dataset="smoke", samples=selected,
                          filter_value="holdout:large")
        with patch("bio_scanner.app.collections.subprocess.Popen") as process, patch("bio_scanner.app.collections.Thread"):
            started = job.start()
        self.assertEqual(started["total"], 2)
        paths = json.loads((job.output / "input.json").read_text())
        self.assertEqual(paths, [str((self.data / "smoke" / s["file"]).resolve()) for s in selected])
        self.assertIn("--manifest", process.call_args.args[0])
        # Save one real-shaped completion record, then verify the link is tied to its selection.
        photo = Path(paths[0]); stat = photo.stat()
        row = dict(path=str(photo), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                   status="analyzed", best=None, hands=0, fingertip_regions=0)
        (job.output / "results.jsonl").write_text(json.dumps(row) + "\n")
        item = job.status()["items"][0]
        self.assertEqual(item["image_url"], "/api/samples/smoke/a")
        self.assertIn("dataset=smoke&sample=a&filter=holdout%3Alarge", item["inspect_url"])
        photo.write_bytes(b"changed source")
        self.assertEqual(job.status()["completed"], 0, "Old analysis cannot describe changed originals")

    def test_catalog_cannot_escape_the_data_root(self):
        outside = self.root / "outside.jpg"; outside.write_bytes(b"outside")
        job = RankingDemo(self.data, self.root / "output", dataset="smoke",
                          samples=[dict(id="outside", file="../../outside.jpg")])
        self.assertEqual(job.photos(), [])
        with self.assertRaises(ValueError):
            job.start()
