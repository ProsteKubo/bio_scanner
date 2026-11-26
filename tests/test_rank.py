import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from bio_scanner.rank import GIB, Job, Scheduler, discover, load_log, search_seed, tree_rss, write_outputs


def analyzed(path: Path, score: int | None, minutiae: int = 0, scored_regions: int = 1, ridges: bool = True) -> dict:
    best = {"score": score, "minutiae": minutiae, "region": "Hand 1 · Index", "stage": "Crop search",
            "method": "Unenhanced", "ridge_support": .2 if ridges else .007,
            "ridges_detected": ridges} if score is not None else None
    return {"path": str(path), "status": "analyzed", "best": best, "hands": 1, "fingertip_regions": 2,
            "scored_regions": scored_regions if best else 0}


class RankTests(unittest.TestCase):
    def test_seed_is_the_aligned_crop_center_and_rotation(self):
        # 90° rotation: aligned x maps to source y, aligned y to source -x, offset (100, 50).
        region = {"nfiq2": {"status": "no_ridge_support"}, "location": "outlined", "width_px": 40, "height_px": 60,
                  "alignment": {"width": 20, "height": 30, "to_source": [0, -1, 100, 1, 0, 50]}}
        seed = search_seed(region)
        self.assertAlmostEqual(seed.x, 85)
        self.assertAlmostEqual(seed.y, 60)
        self.assertAlmostEqual(seed.angle, 90)
        self.assertEqual((seed.width, seed.height), (40, 60))
        self.assertIsNone(search_seed({**region, "location": "estimated"}))
        self.assertIsNone(search_seed({**region, "nfiq2": {"status": "dorsal"}}))

    def test_outputs_rank_ridges_first_then_score_and_link_originals_without_copying(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            photos = root / "photos"
            photos.mkdir()
            names = ["low.jpg", "high.jpg", "tie-more-minutiae.jpg", "blurry.jpg", "none.jpg", "broken.jpg"]
            for name in names:
                (photos / name).write_bytes(b"x")
            output = root / "out"
            (output / "ranked").mkdir(parents=True)
            (output / "ranked" / "keep-me.txt").write_text("user file")
            (output / "ranked" / "stale").symlink_to(photos / "low.jpg")
            records = [
                analyzed(photos / "low.jpg", 12), analyzed(photos / "high.jpg", 40, minutiae=10),
                analyzed(photos / "tie-more-minutiae.jpg", 40, minutiae=30), analyzed(photos / "none.jpg", None),
                # The highest score, but no ridges in the source crop: ranked after every ridge-backed photo.
                analyzed(photos / "blurry.jpg", 60, ridges=False),
                {"path": str(photos / "broken.jpg"), "status": "unreadable", "error": "Could not decode"},
            ]
            ranked, unscored = write_outputs(output, records, photos)

            self.assertEqual([Path(r["path"]).name for r in ranked],
                             ["tie-more-minutiae.jpg", "high.jpg", "low.jpg", "blurry.jpg"])
            self.assertEqual({Path(r["path"]).name for r in unscored}, {"none.jpg", "broken.jpg"})
            links = sorted(p.name for p in (output / "ranked").iterdir() if p.is_symlink())
            self.assertEqual(links, ["0001_ridges_nfiq040_tie-more-minutiae.jpg", "0002_ridges_nfiq040_high.jpg",
                                     "0003_ridges_nfiq012_low.jpg", "0004_noridges_nfiq060_blurry.jpg"])
            first = output / "ranked" / links[0]
            self.assertEqual(first.readlink(), photos / "tie-more-minutiae.jpg")
            self.assertTrue((output / "ranked" / "keep-me.txt").is_file())
            self.assertEqual(len(list((output / "unscored").iterdir())), 2)
            rows = (output / "ranking.csv").read_text().splitlines()
            self.assertTrue(rows[1].startswith("1,True,0.2,40,30,Hand 1 · Index,Crop search,Unenhanced,,,"))
            self.assertEqual(json.loads((output / "ranking.json").read_text())["ranked"][0]["rank"], 1)

            # Inside a container the links should point at the host folder instead.
            write_outputs(output, records, photos, Path("/host/evidence"))
            self.assertEqual((output / "ranked" / links[0]).readlink(), Path("/host/evidence/tie-more-minutiae.jpg"))
            self.assertIn("/host/evidence/high.jpg", (output / "ranking.csv").read_text())

    def test_photo_with_only_unverified_enhancement_scores_stays_unscored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "a.jpg").write_bytes(b"x")
            record = analyzed(root / "a.jpg", None)
            record["unverified_readings"] = [{"score": 41, "method": "FFT ridge-frequency band-pass",
                                              "preservation": "not-preserved", "counts": False}]
            ranked, unscored = write_outputs(root / "out", [record], root)
            self.assertEqual((ranked, len(unscored)), ([], 1))
            row = (root / "out" / "ranking.csv").read_text().splitlines()[1]
            self.assertIn(",41,", row)
            self.assertIn("only unverified enhancement scores (best 41", row)

    def test_resume_log_keeps_latest_record_and_skips_truncated_line(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "results.jsonl"
            log.write_text(json.dumps({"path": "/a.jpg", "status": "failed"}) + "\n"
                           + json.dumps({"path": "/a.jpg", "status": "analyzed"}) + "\n" + '{"path": "/b')
            self.assertEqual(load_log(log), {"/a.jpg": {"path": "/a.jpg", "status": "analyzed"}})

    def test_discovery_is_recursive_case_insensitive_and_skips_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "out").mkdir()
            for name in ("a.JPG", "nested/b.png", "notes.txt", "out/c.jpg"):
                (root / name).write_bytes(b"x")
            found = discover(root, (root / "out").resolve())
            self.assertEqual([p.relative_to(root).as_posix() for p in found], ["a.JPG", "nested/b.png"])

    def test_low_memory_pauses_newest_photo_then_gives_up_when_alone(self):
        class Process:
            pid, exitcode = 1, None

            def kill(self):
                self.killed = True

            def join(self):
                pass

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(reserve_gb=3., jobs=2, timeout=0, profile="balanced", no_rotate=False)
            scheduler = Scheduler([], args, root, root / "results.jsonl")
            old, new = (Job(root / name, {"path": str(root / name)}, 10., 3 * GIB, output=root / f"{name}.json")
                        for name in ("old.jpg", "new.jpg"))
            for started, job in enumerate((old, new)):
                job.process, job.started = Process(), started + 1.
            scheduler.running = [old, new]
            with (patch("bio_scanner.rank.available_memory", return_value=1 * GIB),
                  patch("bio_scanner.rank.tree_rss", return_value=5 * GIB)):
                scheduler.protect()
                self.assertEqual(scheduler.running, [old])
                self.assertEqual(list(scheduler.pending), [new])
                self.assertTrue(new.solo and new.process.killed)
                self.assertEqual(new.estimate, 10 * GIB)
                self.assertFalse((root / "results.jsonl").exists())

                # A photo already running alone cannot be paused for anything else; record it.
                scheduler.protect()
            self.assertEqual(scheduler.running, [])
            record = json.loads((root / "results.jsonl").read_text())
            self.assertEqual((record["status"], record["peak_memory_bytes"]), ("out_of_memory", 5 * GIB))

            # A solo retry waits until nothing else runs.
            scheduler.running = [old]
            with (patch("bio_scanner.rank.available_memory", return_value=30 * GIB),
                  patch("bio_scanner.rank.tree_rss", return_value=GIB),
                  patch.object(Scheduler, "start") as start):
                scheduler.admit()
            start.assert_not_called()

    def test_memory_reading_of_this_process(self):
        import os

        self.assertGreater(tree_rss(os.getpid()), 0)


if __name__ == "__main__":
    unittest.main()
