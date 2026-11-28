"""One local, persistent SourceAFIS process; no matching algorithm is reimplemented."""
import base64
import hashlib
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import selectors
import subprocess
from threading import RLock

VERSION = "SourceAFIS 3.18.1"


class MatcherError(RuntimeError):
    pass


class Engine:
    def __init__(self, cache=None):
        self.jar = Path(os.environ.get("BIO_SCANNER_MATCHER_JAR", "/opt/bio-matcher/matcher.jar"))
        self.cache = Path(cache) if cache else None
        self._process = None
        self._lock = RLock()

    def request(self, payload):
        with self._lock:
            if self._process is None:
                if not self.jar.is_file():
                    raise MatcherError("Reference matcher is unavailable; rebuild the project image")
                self._process = subprocess.Popen(
                    ["java", "-Xmx512m", "-XX:ActiveProcessorCount=2", "-Djava.awt.headless=true", "-jar", str(self.jar)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                )
            process = self._process
            try:
                process.stdin.write(json.dumps(payload) + "\n"); process.stdin.flush()
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    if not selector.select(timeout=120):
                        self.close()
                        raise MatcherError("Reference matcher timed out")
                line = process.stdout.readline()
                if not line:
                    self.close()
                    raise MatcherError("Reference matcher stopped unexpectedly")
                result = json.loads(line)
            except (OSError, ValueError) as exc:
                self.close()
                raise MatcherError("Reference matcher could not complete the request") from exc
            if "error" in result:
                raise MatcherError(result["error"])
            return result

    def extract(self, image, dpi):
        if not isfinite(dpi) or not 100 <= dpi <= 2000:
            raise ValueError("Matching requires a scale between 100 and 2000 PPI")
        if min(image.size) < 16 or max(image.size) > 1600:
            raise ValueError("Matching crop must be 16-1600 pixels per side")
        gray = image.convert("L"); gray.info.clear()
        buffer = BytesIO(); gray.save(buffer, format="PNG"); encoded = buffer.getvalue()
        key = hashlib.sha256(encoded + f"{VERSION}:{dpi:.6f}".encode()).hexdigest()
        path = self.cache / (key + ".json") if self.cache else None
        if path and path.is_file():
            return json.loads(path.read_text())
        result = self.request({"op": "extract", "image": base64.b64encode(encoded).decode(), "dpi": dpi})
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp"); temporary.write_text(json.dumps(result)); temporary.replace(path)
        return result

    def gallery(self, entries):
        return self.request({"op": "gallery", "entries": [{"id": row["id"], "template": row["template"]} for row in entries]})

    def scores(self, template):
        return self.request({"op": "match", "template": template})["scores"]

    def close(self):
        with self._lock:
            process, self._process = self._process, None
            if process:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
