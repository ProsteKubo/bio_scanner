from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import BinaryIO, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .benchmark import DATASETS, EXTRA_DATASETS, samples_in
from .detection import DEFAULT_PROFILE, PROFILES, HandDetector, MediaPipeDetector, model_path
from .hand_pose import HandPoseRefiner, pose_model_path
from .pipeline import (
    IMAGE_SIZE_ERROR, MAX_IMAGE_BYTES, ScaleEstimate, analyze_image, inspect_pad, load_image, parse_crop,
)


STATIC = Path(__file__).with_name("static")
SAMPLE_DATASETS = {
    **DATASETS, **EXTRA_DATASETS,
    "coco-hand": "COCO-WholeBody fingertips", "pad-audit": "Close-up hands",
    "fingerprint-reference": "Controlled fingerprint references",
}


@asynccontextmanager
async def uploaded_image(request: Request):
    declared_size = request.headers.get("content-length", "")
    if declared_size.isascii() and declared_size.isdecimal() and int(declared_size) > MAX_IMAGE_BYTES:
        raise HTTPException(413, IMAGE_SIZE_ERROR)
    with SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b") as data:
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > MAX_IMAGE_BYTES:
                raise HTTPException(413, IMAGE_SIZE_ERROR)
            if chunk:
                await run_in_threadpool(data.write, chunk)
        yield data


def inspect_uploaded_pad(data: bytes | BinaryIO, crop: str) -> dict:
    return inspect_pad(load_image(data), parse_crop(crop))


def analyze_upload(
    data: bytes | BinaryIO, detector: HandDetector, crop: str | None, *, previews: bool = False,
    rotate_on_miss: bool = False, pose_refiner: HandPoseRefiner | None = None,
    reference_length_px: float | None = None, reference_length_mm: float | None = None,
) -> dict:
    selected_area = parse_crop(crop) if crop is not None else None
    if (reference_length_px is None) != (reference_length_mm is None):
        raise ValueError("Provide both the reference line's pixel and millimeter lengths.")
    calibration = (
        ScaleEstimate.from_reference_line(reference_length_px, reference_length_mm)
        if reference_length_px is not None and reference_length_mm is not None else None
    )
    retry = getattr(detector, "detect_view", detector.detect) if rotate_on_miss else None
    return analyze_image(
        load_image(data), detector, selected_area, previews=previews, rotation_retry=retry,
        pose_refiner=pose_refiner, scale_calibration=calibration,
    )


def create_app(detector: HandDetector | None = None) -> FastAPI:
    data_dir = Path(os.environ.get("BIO_SCANNER_DATA", "data"))
    report = Path(os.environ.get("BIO_SCANNER_REPORT", "results/benchmark.json"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        models = {}
        try:
            for profile in PROFILES:
                models[profile] = MediaPipeDetector.for_profile(model_path(), profile) if detector is None else detector
            app.state.detectors = models
            pose_path = pose_model_path()
            app.state.pose_refiner = HandPoseRefiner(pose_path) if detector is None and pose_path.is_file() else None
            app.state.samples = {
                dataset: {sample["id"]: sample for sample in samples_in(data_dir, dataset)}
                for dataset in SAMPLE_DATASETS
            }
            yield
        finally:
            if detector is None:
                for model in models.values():
                    model.close()

    app = FastAPI(title="BIO Scanner", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/samples")
    def samples(request: Request) -> dict:
        return {
            dataset: {"name": name, "samples": list(request.app.state.samples[dataset].values())}
            for dataset, name in SAMPLE_DATASETS.items()
            if request.app.state.samples[dataset]
        }

    @app.get("/api/samples/{dataset}/{image_id}")
    def sample_image(request: Request, dataset: str, image_id: str) -> FileResponse:
        sample = request.app.state.samples.get(dataset, {}).get(image_id)
        if sample:
            folder = (data_dir / dataset).resolve()
            image = (folder / sample["file"]).resolve()
            if image.is_relative_to(folder) and image.is_file():
                return FileResponse(image)
        raise HTTPException(404, "Sample image unavailable.")

    @app.get("/api/benchmark")
    def benchmark() -> FileResponse:
        if not report.is_file():
            raise HTTPException(404, "Local benchmark has not been run.")
        return FileResponse(report, media_type="application/json")

    @app.get("/api/benchmark/11k-full")
    def full_11k_benchmark() -> dict:
        path = report.with_name("11k-hands-full.json")
        if not path.is_file():
            raise HTTPException(404, "Full 11k Hands benchmark has not been run.")
        run = json.loads(path.read_text())
        return {"profile": run["profile"], "summary": run["summary"]}

    @app.get("/api/benchmark/alignment")
    def alignment_benchmark() -> FileResponse:
        path = report.with_name("alignment-benchmark.json")
        if not path.is_file():
            raise HTTPException(404, "Alignment benchmark has not been run.")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/benchmark/fingertips")
    def fingertip_benchmark() -> dict:
        reports = {}
        for key, name in (("before", "fingertip-before.json"), ("current", "fingertip-benchmark.json")):
            path = report.with_name(name)
            if path.is_file():
                payload = json.loads(path.read_text())
                reports[key] = {
                    "datasets": {dataset: run["summary"] for dataset, run in payload["datasets"].items()},
                    "texture_controls": payload["texture_controls"],
                    "closeup_controls": payload.get("closeup_controls", {}),
                }
        if "current" not in reports:
            raise HTTPException(404, "Fingertip benchmark has not been run.")
        return reports

    @app.get("/api/benchmark/texture")
    def texture_benchmark() -> FileResponse:
        path = report.with_name("texture-audit.json")
        if not path.is_file():
            raise HTTPException(404, "Local texture audit has not been run.")
        return FileResponse(path, media_type="application/json")

    @app.post("/api/analyze")
    async def analyze(
        request: Request, crop: str | None = None,
        profile: Literal["baseline", "full-frame", "balanced"] = DEFAULT_PROFILE,
        previews: bool = False,
        rotate_on_miss: bool = False,
        reference_length_px: float | None = None,
        reference_length_mm: float | None = None,
    ) -> dict:
        try:
            async with uploaded_image(request) as data:
                return await run_in_threadpool(
                    analyze_upload, data, app.state.detectors[profile], crop,
                    previews=previews, rotate_on_miss=rotate_on_miss, pose_refiner=app.state.pose_refiner,
                    reference_length_px=reference_length_px, reference_length_mm=reference_length_mm,
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/inspect-pad")
    async def inspect(request: Request, crop: str) -> dict:
        try:
            async with uploaded_image(request) as data:
                return await run_in_threadpool(inspect_uploaded_pad, data, crop)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


app = create_app()
