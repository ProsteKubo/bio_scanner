"""Protect original inputs and subject boundaries in the reproduction tools."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_data import download, install_manifest
from reproduce import preflight


class ReproductionBoundaryTests(unittest.TestCase):
    def test_conflicting_original_is_preserved_without_network_access(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "original.jpg"; photo.write_bytes(b"existing original")
            with patch("prepare_data.urlopen") as network, self.assertRaises(ValueError):
                download("https://example.invalid/image", photo, hashlib.sha256(b"different bytes").hexdigest())
            self.assertEqual(photo.read_bytes(), b"existing original")
            network.assert_not_called()

    def test_catalog_expansion_preserves_other_samples_and_rejects_changed_labels(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a = {"id": "a", "file": "a.jpg", "subject": 1, "split": "development"}
            b = {"id": "b", "file": "b.jpg", "subject": 2, "split": "holdout"}
            install_manifest(root, "sample", {"samples": [a]})
            install_manifest(root, "sample", {"samples": [b]})
            path = root / "sample/manifest.json"; before = path.read_bytes()
            self.assertEqual(json.loads(before)["samples"], [a, b])
            with self.assertRaises(ValueError):
                install_manifest(root, "sample", {"samples": [{**a, "split": "holdout"}]})
            self.assertEqual(path.read_bytes(), before)

    def test_subject_leakage_stops_before_an_experiment(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); dataset = root / "fingerprint-reference-full"; dataset.mkdir()
            rows = []
            for index, split in enumerate(("development", "holdout")):
                name = f"{index}.jpg"; (dataset / name).write_bytes(b"boundary fixture")
                rows.append({"id": str(index), "file": name, "subject": 1, "split": split})
            (dataset / "manifest.json").write_text(json.dumps({"samples": rows}))
            with self.assertRaisesRegex(ValueError, "Subject overlap"):
                preflight(root, "quick", [("scale", None, [], None)])


if __name__ == "__main__":
    unittest.main()
