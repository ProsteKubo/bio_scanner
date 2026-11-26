import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import SpooledTemporaryFile
from threading import Event
from typing import BinaryIO, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .benchmark import DATASETS, EXTRA_DATASETS, samples_in
from .detection import DEFAULT_PROFILE, PROFILES, HandDetector, MediaPipeDetector, model_path
from .hand_pose import HandPoseRefiner, pose_model_path
from .nfiq2 import scan_ppi
from .nfiq_search import Crop, search, validate_crop
from .pipeline import (
    IMAGE_SIZE_ERROR, MAX_IMAGE_BYTES, ScaleEstimate, analyze_image, inspect_pad, load_image, parse_crop,
)


STATIC = Path(__file__).with_name("static")
SAMPLE_DATASETS = {
    "showcase": "Fingerprint showcase",
    **DATASETS, **EXTRA_DATASETS,
    "coco-hand": "COCO-WholeBody fingertips", "pad-audit": "Close-up hands",
    "fingerprint-reference": "Controlled fingerprint references",
    "lighting": "Lighting comparisons",
    "iitd-palmprint": "IITD Touchless Palmprint",
    "onehand10k": "OneHand10K (256 × 256)",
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


def reference_scale(length_px: float | None, length_mm: float | None) -> ScaleEstimate | None:
    if (length_px is None) != (length_mm is None):
        raise ValueError("Provide both the reference line's pixel and millimeter lengths.")
    return ScaleEstimate.from_reference_line(length_px, length_mm) if length_px is not None and length_mm is not None else None


def candidate_scale(length_px, length_mm, landmark_ppi, contact_scan):
    scale = reference_scale(length_px, length_mm)
    if scale is None and landmark_ppi is not None and not contact_scan:
        scale = ScaleEstimate(landmark_ppi / 25.4, "mediapipe_world_landmarks")
    return scale


def inspect_uploaded_pad(
    data: bytes | BinaryIO, crop: str, reference_length_px: float | None = None,
    reference_length_mm: float | None = None, contact_scan: bool = False, landmark_ppi: float | None = None,
) -> dict:
    calibration = candidate_scale(reference_length_px, reference_length_mm, landmark_ppi, contact_scan)
    return inspect_pad(load_image(data), parse_crop(crop), calibration, contact_scan=contact_scan)


def inspect_uploaded_candidate(
    data: bytes | BinaryIO, rectangle: str, reference_length_px: float | None = None,
    reference_length_mm: float | None = None, contact_scan: bool = False, landmark_ppi: float | None = None,
) -> dict:
    try:
        crop = Crop(*map(float, rectangle.split(",")))
    except (TypeError, ValueError) as exc:
        raise ValueError("Provide the crop center, width, height and rotation.") from exc
    image = load_image(data)
    crop = validate_crop(crop, image.size)
    factor = min(1., 1200 / max(crop.width, crop.height))
    raster = crop.raster(image)
    raster.info.update(image.info)
    ppi = scan_ppi(image)
    if ppi is not None:
        raster.info["dpi"] = (ppi * factor, ppi * factor)
    calibration = candidate_scale(reference_length_px, reference_length_mm, landmark_ppi, contact_scan)
    if calibration is not None and factor != 1:
        calibration = replace(
            calibration,
            pixels_per_mm=calibration.pixels_per_mm * factor,
            reference_length_px=(
                calibration.reference_length_px * factor
                if calibration.reference_length_px is not None else None
            ),
        )
    result = inspect_pad(raster, (0, 0, 1, 1), calibration, contact_scan=contact_scan)
    result["selected_source_crop"] = {
        "center_x_px": round(crop.x, 3),
        "center_y_px": round(crop.y, 3),
        "width_px": round(crop.width, 3),
        "height_px": round(crop.height, 3),
        "angle_deg": round(crop.angle, 3),
        "polygon": [{"x": round(x, 2), "y": round(y, 2)} for x, y in crop.polygon()],
    }
    return result


def search_uploaded_pad(
    data: BinaryIO, rectangle: str, reference_length_px: float | None,
    reference_length_mm: float | None, contact_scan: bool, cancelled: Event, landmark_ppi: float | None = None,
) -> dict:
    try:
        crop = Crop(*map(float, rectangle.split(",")))
    except (TypeError, ValueError) as exc:
        raise ValueError("Provide the crop center, width, height and rotation.") from exc
    image = load_image(data)
    calibration = candidate_scale(reference_length_px, reference_length_mm, landmark_ppi, contact_scan)
    ppi, method = None, None
    if calibration is not None:
        ppi, method = calibration.pixels_per_mm * 25.4, calibration.method
    elif contact_scan:
        ppi, method = scan_ppi(image), "scan_metadata"
    return search(image, crop, ppi, method, capture="contact_scan" if contact_scan else "photo", cancelled=cancelled)


def analyze_upload(
    data: bytes | BinaryIO, detector: HandDetector, crop: str | None, *, previews: bool = False,
    rotate_on_miss: bool = False, pose_refiner: HandPoseRefiner | None = None,
    reference_length_px: float | None = None, reference_length_mm: float | None = None,
) -> dict:
    selected_area = parse_crop(crop) if crop is not None else None
    calibration = reference_scale(reference_length_px, reference_length_mm)
    retry = getattr(detector, "detect_view", detector.detect) if rotate_on_miss else None
    return analyze_image(
        load_image(data), detector, selected_area, previews=previews, rotation_retry=retry,
        pose_refiner=pose_refiner, scale_calibration=calibration, score_quality=previews,
    )


def apply_dataset_showcase(catalog: dict, report: Path) -> None:
    if not report.is_file():
        return
    showcase = json.loads(report.read_text())
    for rank, reading in enumerate(showcase["selected"], 1):
        source = reading["dataset"]
        record = reading["record"]
        evidence = {"rank": rank, "kind": reading["kind"], "nfiq": reading["nfiq"],
                    "ridge_support": reading["ridge_support"], "finger": reading.get("finger")}
        sample = catalog.get(source, {}).get(reading["sample"])
        if sample is not None:
            sample.update(showcase=evidence, texture_crop=reading["texture_crop"])
        key = f"{source}:{reading['sample']}"
        label = record.get("label") or record["id"]
        source_name = SAMPLE_DATASETS.get(source, source)
        group = {"photo": "Scene photos", "reference": "Contactless references", "optical": "Optical references"}[
            reading["kind"]]
        catalog["showcase"][key] = {**record, "id": key, "source_dataset": source, "source_id": reading["sample"],
                                    "group": group, "label": f"{source_name} · {label}", "showcase": evidence,
                                    "texture_crop": reading["texture_crop"]}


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
            apply_dataset_showcase(app.state.samples, report.with_name("dataset-showcase.json"))
            scene_report = report.with_name("contrast-scenes.json")
            app.state.contrast_scenes = json.loads(scene_report.read_text()) if scene_report.is_file() else []
            for case in app.state.contrast_scenes:
                if case["scene"] == "HaGRID":
                    sample = app.state.samples.get("hagrid-v2", {}).get(case["sample"])
                    if sample is not None:
                        sample.setdefault("texture_crop", case["rectangle"])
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
            root = data_dir.resolve()
            folder = (root / sample.get("source_dataset", dataset)).resolve()
            image = (folder / sample["file"]).resolve()
            if folder.is_relative_to(root) and image.is_relative_to(folder) and image.is_file():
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

    @app.get("/api/benchmark/local-hand-datasets")
    def local_hand_benchmark() -> dict:
        path = report.with_name("local-hand-datasets.json")
        if not path.is_file():
            raise HTTPException(404, "Imported hand datasets have not been audited.")
        run = json.loads(path.read_text())
        return {"profile": run["profile"], "summary": run["summary"]}

    @app.get("/api/benchmark/nfiq2")
    def nfiq2_benchmark() -> FileResponse:
        path = report.with_name("nfiq2-audit.json")
        if not path.is_file():
            raise HTTPException(404, "NFIQ 2 audit has not been run.")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/benchmark/hagrid-v2")
    def hagrid_native_benchmark() -> FileResponse:
        path = report.with_name("hagrid-v2-audit.json")
        if not path.is_file():
            raise HTTPException(404, "Native HaGRID audit has not been run.")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/benchmark/lighting")
    def lighting_benchmark() -> FileResponse:
        path = report.with_name("lighting-audit.json")
        if not path.is_file():
            raise HTTPException(404, "Lighting audit has not been run.")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/benchmark/enhancement")
    def enhancement_benchmark() -> dict:
        path = report.with_name("enhancement-audit.json")
        if not path.is_file():
            raise HTTPException(404, "Enhancement audit has not been run.")
        payload = json.loads(path.read_text())
        payload["contrast_scenes"] = app.state.contrast_scenes
        holdout = report.with_name("contrast-holdout.json")
        if holdout.is_file():
            payload["contrast_holdout"] = json.loads(holdout.read_text())["methods"]
        repeated = report.with_name("contrast-holdout-all.json")
        if repeated.is_file():
            captures = json.loads(repeated.read_text())
            payload["contrast_all_captures"] = captures["methods"]
        scale_check = report.with_name("contrast-scale-check.json")
        if scale_check.is_file():
            scale = json.loads(scale_check.read_text())
            payload["optical_scale_check"] = {k: scale[k] for k in ("comparable", "median_absolute_relative_error")}
        return payload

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
    async def inspect(
        request: Request, crop: str, reference_length_px: float | None = None, reference_length_mm: float | None = None,
        contact_scan: bool = False, landmark_ppi: float | None = None,
    ) -> dict:
        try:
            async with uploaded_image(request) as data:
                return await run_in_threadpool(
                    inspect_uploaded_pad, data, crop, reference_length_px, reference_length_mm, contact_scan,
                    landmark_ppi,
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/inspect-candidate")
    async def inspect_candidate(
        request: Request, rectangle: str, reference_length_px: float | None = None,
        reference_length_mm: float | None = None, contact_scan: bool = False, landmark_ppi: float | None = None,
    ) -> dict:
        try:
            async with uploaded_image(request) as data:
                return await run_in_threadpool(
                    inspect_uploaded_candidate, data, rectangle, reference_length_px, reference_length_mm, contact_scan, landmark_ppi,
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/nfiq2/search")
    async def search_pad(
        request: Request, rectangle: str, reference_length_px: float | None = None,
        reference_length_mm: float | None = None, contact_scan: bool = False, landmark_ppi: float | None = None,
    ) -> dict:
        cancelled = Event()

        async def cancel_on_disconnect() -> None:
            if (await request.receive())["type"] == "http.disconnect":
                cancelled.set()

        try:
            async with uploaded_image(request) as data:
                watcher = asyncio.create_task(cancel_on_disconnect())
                try:
                    return await run_in_threadpool(
                        search_uploaded_pad, data, rectangle, reference_length_px, reference_length_mm, contact_scan,
                        cancelled, landmark_ppi,
                    )
                finally:
                    watcher.cancel()
                    with suppress(asyncio.CancelledError):
                        await watcher
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


app = create_app()
