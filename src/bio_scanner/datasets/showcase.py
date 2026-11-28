"""The reviewed Showcase collection references originals in their existing datasets."""
import json
from pathlib import Path


def showcase_samples(root: Path) -> list[dict]:
    manifest = json.loads(Path(__file__).with_suffix(".json").read_text())
    return [sample for sample in manifest["samples"]
            if (root / sample["source_dataset"] / sample["file"]).is_file()]
