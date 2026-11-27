"""Manual ranking jobs scoped to the dataset and filter selected in the inspector."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import gettempdir
from threading import RLock, Thread
from urllib.parse import urlencode

from bio_scanner.app.rank import FINISHED, load_log, review_ordering
from bio_scanner.quality.usefulness import MIN_SOURCE_SUPPORT, record_assessment
from bio_scanner.quality.enhancement_study import SCORING_POLICY_VERSION


class RankingDemo:
    def __init__(self, data_dir: Path, output: Path | None = None, *, dataset="pad-audit", samples=None,
                 filter_value="", section="wild", limit=0):
        self.dataset, self.filter_value, self.section, self.limit = dataset, filter_value, section, limit
        self.source = (data_dir / "pad-audit" / "images").resolve() if dataset == "pad-audit" else data_dir.resolve()
        self.samples = {}
        if samples is None:
            samples = [{"id": p.stem, "file": "images/" + p.name} for p in self.source.glob("*.jpg")]
        for sample in samples:
            folder = (data_dir / sample.get("source_dataset", dataset)).resolve()
            path = (folder / sample["file"]).resolve()
            if folder.is_relative_to(data_dir.resolve()) and path.is_relative_to(folder) and path.is_file():
                self.samples[str(path)] = sample["id"]
        self.output = output or Path(os.environ.get(
            "BIO_SCANNER_RANKING_OUTPUT", str(Path(gettempdir()) / "bio-scanner-ranking-demo"),
        ))
        self._lock = RLock()
        self._process = None
        self._state = "idle"
        self._error = None

    def photos(self):
        return [Path(path) for path in self.samples]

    def _records(self):
        paths = {str(photo.resolve()): photo for photo in self.photos()}
        records = []
        for path, row in load_log(self.output / "results.jsonl").items():
            photo = paths.get(path)
            if photo is None:
                continue
            stat = photo.stat()
            if row.get("size") == stat.st_size and row.get("mtime_ns") == stat.st_mtime_ns:
                records.append(row)
        return records

    def status(self):
        with self._lock:
            photos, records = self.photos(), self._records()
            reviewed = sorted(records, key=review_ordering)
            items = []
            for position, row in enumerate(reviewed, 1):
                best = row.get("best") or {}
                usefulness = record_assessment(row)
                policy_current = row.get("scoring_policy_version") == SCORING_POLICY_VERSION
                if not policy_current:
                    usefulness = {**usefulness, "legacy": True}
                selected = usefulness.get("candidate") or {}
                sample = self.samples[row["path"]]
                if best:
                    note = f"{best['region']} · {best['stage']} · {best['method']}"
                elif row["status"] not in FINISHED:
                    note = row.get("error", row["status"])
                elif not row.get("hands") and not row.get("fingertip_regions"):
                    note = "No hand or fingertip candidate found."
                else:
                    note = "No source-backed quality score; inspect the photo if needed."
                if selected:
                    note = selected.get("label", "Candidate crop")
                    if selected.get("score_method"):
                        note += " · " + selected["score_method"]
                items.append({
                    "position": position, "sample": sample, "filename": Path(row["path"]).name,
                    "status": row["status"], "score": selected.get("score"), "scoring_policy_current": policy_current,
                    "ridges_detected": selected.get("source_status") == "supported"
                    and (selected.get("source_support") or 0) >= MIN_SOURCE_SUPPORT,
                    "ridge_support": selected.get("source_support"), "note": note,
                    "usefulness": usefulness, "best_scoring_score": best.get("score"),
                    "image": row.get("image"), "source_polygon": selected.get("source_polygon"),
                    "image_url": f"/api/samples/{self.dataset}/{sample}",
                    "inspect_url": ("/controlled" if self.section == "controlled" else "/") + "?" + urlencode({
                        "dataset": self.dataset, "sample": sample, "filter": self.filter_value}),
                })
            state = self._state
            if state == "idle" and photos and len(records) == len(photos):
                state = "saved"
            return {
                "dataset": self.dataset, "filter": self.filter_value, "limit": self.limit,
                "state": state, "total": len(photos), "completed": len(records), "items": items,
                "outdated_results": any(not item["scoring_policy_current"] for item in items),
                "scoring_policy_version": SCORING_POLICY_VERSION,
                "error": self._error, "csv_available": (self.output / "review.csv").is_file(),
                "note": "Review order only. Originals stay in place; this does not establish identity.",
            }

    def start(self):
        with self._lock:
            if self._state == "running":
                return self.status()
            if not self.photos():
                raise ValueError("No local photos match this dataset and filter.")
            self.output.mkdir(parents=True, exist_ok=True)
            # An explicit button press starts a fresh analysis. GET never starts work.
            self._error = None
            for name in ("results.jsonl", "ranking.csv", "ranking.json", "review.csv"):
                (self.output / name).unlink(missing_ok=True)
            manifest = self.output / "input.json"
            manifest.write_text(json.dumps([str(path) for path in self.photos()]))
            log = (self.output / "run.log").open("w")
            try:
                command = [sys.executable, "-m", "bio_scanner.app.rank", str(self.source), str(self.output),
                           "--jobs", "1", "--timeout", "10", "--rerun", "--manifest", str(manifest)]
                link_root = os.environ.get("BIO_SCANNER_RANKING_LINK_ROOT") if self.dataset == "pad-audit" else os.environ.get("BIO_SCANNER_DATA_LINK_ROOT")
                if link_root:
                    command.extend(("--link-root", link_root))
                self._process = subprocess.Popen(
                    command,
                    stdout=log, stderr=log, start_new_session=True,
                )
            finally:
                log.close()
            self._state = "running"
            process = self._process
            Thread(target=self._finish, args=(process,), daemon=True).start()
            return self.status()

    def _finish(self, process):
        code = process.wait()
        with self._lock:
            if self._process is not process or self._state != "running":
                return
            records = self._records()
            if code == 0 and len(records) == len(self.photos()) and all(r["status"] in FINISHED for r in records):
                self._state = "complete"
            else:
                self._state = "failed"
                self._error = "Some photos did not finish. Completed results remain available; run again to retry."

    def cancel(self):
        with self._lock:
            process = self._process
            if self._state != "running" or process is None:
                return self.status()
            self._state = "cancelled"
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        return self.status()
