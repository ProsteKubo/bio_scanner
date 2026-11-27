"""Probe e-INFRA image models with generated drawings. No input-photo option."""
import argparse
import base64
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFilter


BASE_URL = "https://llm.ai.e-infra.cz/v1"
# Deduplicate aliases by probing the canonical model IDs.
CANDIDATES = (
    "qwen3.8-flash-next", "glm-5.3-flash", "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-thinking", "vllm-sr-d3-flash", "qwen3.8-27b",
    "gemma4", "mini",
)
COLORS = {
    "blue": (37, 74, 153), "purple": (143, 52, 157),
    "yellow": (238, 213, 124), "green": (57, 116, 78),
    "red": (164, 51, 69), "gray": (118, 118, 118),
}
READINESS_PROMPT = (
    "Inspect the attached synthetic illustration. Give ONLY a JSON object with background "
    "(blue, purple, yellow, green, red, or gray), hand (boolean, true if a recognizable hand is drawn), "
    "and ready (boolean, true if a visible, reasonably sharp palm center including its drawn crease "
    "lines can be cropped, at least about 24 pixels across in the 384-pixel image). Partial fingers "
    "are allowed. A covered or very blurred palm and a scene with no hand have ready=false."
)
LOCALIZATION_PROMPT = (
    "Inspect the attached generated drawing. Return ONLY a JSON object with keys quadrant and rotation_deg_ccw. "
    "Split the original image into equal quadrants. Locate the center of the palm using one of top_left, "
    "top_right, bottom_left, bottom_right. For rotation_deg_ccw, give the counterclockwise image rotation "
    "that would point the fingers up, limited to -90, 0, 90, or 180 integer degrees. "
    "If there is no recognizable hand, return quadrant=none and rotation_deg_ccw=null."
)
QUADRANT_PROMPT = (
    'Locate the center of the illustrated hand palm in one of the four equal image quadrants. Return only '
    '{"quadrant":"top_left"} with your choice of top_left, top_right, bottom_left, bottom_right, or none '
    'if there is no recognizable hand.'
)


def load_key() -> str:
    key = os.environ.get("E_INFRA_API_KEY")
    if key:
        return key
    credentials = Path(os.environ.get("DSH_HOME", Path.home() / ".dsh")) / ".credentials.yaml"
    if credentials.exists():
        match = re.search(r"""E_INFRA_API_KEY:\s*["']?([^\s,}"']+)""", credentials.read_text())
        if match:
            return match[1]
    raise SystemExit("Set E_INFRA_API_KEY or configure the DSH credential.")


def make_fixtures(folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    fixtures = (
        ("open-palm", "blue", True, True),
        ("blurred-palm", "green", True, False),
        ("occluded-palm", "purple", True, False),
        ("small-sharp-palm", "gray", True, True),
        ("empty", "yellow", False, False),
        ("distractors", "red", False, False),
        ("clipped-thumb", "yellow", True, True),
        ("clipped-palm", "blue", True, False),
        ("tiny-palm", "purple", True, False),
        ("hidden-fingertips", "red", True, True),
    )
    records = []
    for name, background, hand, ready in fixtures:
        canvas = Image.new("RGB", (384, 384), COLORS[background])
        draw = ImageDraw.Draw(canvas)
        if hand:
            skin, crease = "#ffdcad", "#8a493b"
            draw.rounded_rectangle((130, 176, 273, 306), radius=30, fill=skin)
            draw.rectangle((165, 266, 235, 355), fill=skin)
            for x, top, bottom in ((132, 81, 215), (171, 43, 211), (210, 62, 212), (250, 104, 222)):
                draw.rounded_rectangle((x, top, x + 30, bottom), radius=15, fill=skin)
            draw.line(((150, 257), (95, 205), (67, 187)), fill=skin, width=39, joint="curve")
            draw.ellipse((49, 170, 90, 208), fill=skin)
            line = ((151, 209), (186, 225), (203, 257), (204, 285))
            draw.line(line, fill=crease, width=4, joint="curve")
            draw.line(((176, 251), (213, 225), (255, 213)), fill=crease, width=4)
            draw.line(((184, 275), (228, 258), (254, 254)), fill=crease, width=4)
        if name == "blurred-palm":
            canvas = canvas.filter(ImageFilter.GaussianBlur(14))
        if name == "occluded-palm":
            draw.rectangle((78, 185, 294, 342), fill="#374151", outline="#edf2fa", width=4)
        if name == "small-sharp-palm":
            thumbnail = canvas.resize((170, 170), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", canvas.size, COLORS[background])
            canvas.paste(thumbnail, (108, 90))
        if name in ("clipped-thumb", "clipped-palm"):
            offset = -72 if name == "clipped-thumb" else -225
            clipped = Image.new("RGB", canvas.size, COLORS[background])
            clipped.paste(canvas, (offset, 0))
            canvas = clipped
        if name == "tiny-palm":
            thumbnail = canvas.resize((48, 48), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", canvas.size, COLORS[background])
            canvas.paste(thumbnail, (58, 56))
        if name == "hidden-fingertips":
            draw.rectangle((96, 36, 295, 151), fill="#374151", outline="#edf2fa", width=4)
        if name == "distractors":
            draw.ellipse((82, 86, 231, 225), fill="#fbd698")
            draw.rounded_rectangle((196, 240, 314, 313), radius=19, fill="#fbd698")
        path = folder / f"{name}.png"
        canvas.save(path)
        records.append({"id": name, "file": str(path), "background": background, "hand": hand, "ready": ready})
    return records


def api_request(path: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = Request(f"{BASE_URL}/{path}", data=data, headers={
        "Authorization": f"Bearer {key}", "x-litellm-api-key": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def probe(
    model: str, sample: dict, key: str, *, message: str = READINESS_PROMPT,
    fields: tuple[str, ...] = ("background", "hand", "ready"),
) -> dict:
    image = base64.b64encode(Path(sample["file"]).read_bytes()).decode("ascii")
    body = {"model": model, "temperature": 0, "max_tokens": 768, "messages": [
        {"role": "user", "content": [{"type": "text", "text": message},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}]},
    ]}
    start = perf_counter()
    result = {"sample": sample["id"]}
    try:
        for attempt in range(3):
            try:
                response = api_request("chat/completions", key, body)
                break
            except HTTPError as error:
                if error.code != 429 or attempt == 2 or model == "vllm-sr-d3-flash":
                    raise
                sleep(1.2 * (attempt + 1))
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        match = re.search(r"\{[^{}]*\}", text)
        prediction = json.loads(match[0]) if match else {}
        result.update(response_model=response.get("model"), prediction=prediction, finish=choice.get("finish_reason"))
        result["correct"] = {field: field in prediction and prediction[field] == sample[field] for field in fields}
        if not prediction:
            result["answer"] = text[:200]
    except HTTPError as error:
        result["error"] = f"HTTP {error.code}"
    except (URLError, TimeoutError, ValueError, KeyError, IndexError) as error:
        result["error"] = str(error).replace(key, "[redacted]")[:200]
    result["seconds"] = round(perf_counter() - start, 2)
    return result


def localization_fixtures(folder: Path) -> list[dict]:
    base = {item["id"]: item for item in make_fixtures(folder / "base")}
    with Image.open(base["open-palm"]["file"]) as drawing:
        template = drawing.crop((43, 39, 278, 360))
    positions = ((48, 36), (247, 42), (40, 247), (249, 245))
    quadrants = ("top_left", "top_right", "bottom_left", "bottom_right")
    fixtures = []
    for index in range(12):
        quadrant = index % len(quadrants)
        angle = (0, 90, 180, -90)[(quadrant + index // 4) % 4]
        scale = (0.42, 0.32, 0.22)[index // 4]
        patch = template.rotate(angle, expand=True)
        patch = patch.resize(tuple(round(length * scale) for length in patch.size), Image.Resampling.LANCZOS)
        image = Image.new("RGB", (384, 384), COLORS["blue"])
        image.paste(patch, positions[quadrant])
        image_id = f"hint-{index + 1:02d}"
        path = folder / f"{image_id}.png"
        image.save(path)
        fixtures.append({"id": image_id, "file": str(path), "quadrant": quadrants[quadrant],
                         "rotation_deg_ccw": 180 if angle == 180 else -angle})
    for sample in (base["empty"], base["distractors"]):
        fixtures.append({"id": sample["id"], "file": sample["file"], "quadrant": "none", "rotation_deg_ccw": None})
    return fixtures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e-infra-synthetic.json"))
    parser.add_argument("--model", action="append", choices=CANDIDATES)
    parser.add_argument("--fixture", action="append")
    parser.add_argument("--localization", action="store_true", help="Test quadrant hints on generated drawings.")
    parser.add_argument("--quadrant-only", action="store_true", help="Test location hints without an angle request.")
    args = parser.parse_args()
    key = load_key()
    if args.localization or args.quadrant_only:
        fixtures = localization_fixtures(args.output.parent / "synthetic-localization")
        selected_models = ("gemma4", "qwen3.8-flash-next")
        prompt, fields = (
            (QUADRANT_PROMPT, ("quadrant",)) if args.quadrant_only
            else (LOCALIZATION_PROMPT, ("quadrant", "rotation_deg_ccw"))
        )
    else:
        fixtures = make_fixtures(args.output.parent / "synthetic-vision")
        selected_models = CANDIDATES
        prompt, fields = READINESS_PROMPT, ("background", "hand", "ready")
    available = {item["id"] for item in api_request("models", key)["data"]}
    candidates = [name for name in (args.model or selected_models) if name in available]
    selected = [item for item in fixtures if not args.fixture or item["id"] in args.fixture]
    outcomes = {model: [] for model in candidates}
    lookups = [(model, item) for model in candidates for item in selected]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = pool.map(lambda job: probe(*job, key, message=prompt, fields=fields), lookups)
        for (model, item), outcome in zip(lookups, jobs, strict=True):
            outcomes[model].append(outcome)
            print(model, item["id"], outcome.get("correct", outcome.get("error")), outcome["seconds"], flush=True)
    review = {
        item["id"]: [
            {"model": model, "prediction": row.get("prediction"), "correct": row.get("correct")}
            for model, rows in outcomes.items() for row in rows
            if row["sample"] == item["id"] and row.get("correct") and not all(row["correct"].values())
        ]
        for item in selected
    }
    disagreements = [
        item["id"] for item in selected
        if len({json.dumps([row.get("prediction", {}).get(field) for field in fields], sort_keys=True)
                for rows in outcomes.values() for row in rows if row["sample"] == item["id"]}) > 1
    ]
    args.output.write_text(json.dumps({
        "fixtures": selected, "models": outcomes,
        "review": {sample: rows for sample, rows in review.items() if rows},
        "model_disagreements": disagreements,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
