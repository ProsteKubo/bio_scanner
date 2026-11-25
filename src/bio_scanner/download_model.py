import argparse
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from .detection import model_path
from .hand_pose import pose_model_path


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_BYTES = 7_819_105
POSE_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
)
POSE_ARCHIVE_SHA256 = "45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d"
POSE_MODEL_SHA256 = "39e858936bca0f94c09847d4e70b68a51d6c0adac61f36b457fcadb54621cd29"
POSE_ARCHIVE_LIMIT = 64 * 1024 * 1024


def download_model(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with urlopen(MODEL_URL, timeout=30) as response, temporary_path.open("wb") as output:
            output.write(response.read(MODEL_BYTES + 1))
        with temporary_path.open("rb") as downloaded:
            if file_digest(downloaded, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("Downloaded Hand Landmarker model did not match its SHA-256 checksum.")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def download_pose_model(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        with destination.open("rb") as existing:
            if file_digest(existing, "sha256").hexdigest() == POSE_MODEL_SHA256:
                return
    with urlopen(POSE_URL, timeout=60) as response:
        content = BytesIO(response.read(POSE_ARCHIVE_LIMIT + 1))
    if file_digest(content, "sha256").hexdigest() != POSE_ARCHIVE_SHA256:
        raise ValueError("Downloaded RTMPose archive did not match its SHA-256 checksum.")
    content.seek(0)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with ZipFile(content) as archive, temporary_path.open("wb") as output:
            model, = (entry for entry in archive.namelist() if entry.endswith("/end2end.onnx"))
            with archive.open(model) as source:
                copyfileobj(source, output)
        with temporary_path.open("rb") as downloaded:
            if file_digest(downloaded, "sha256").hexdigest() != POSE_MODEL_SHA256:
                raise ValueError("Downloaded RTMPose model did not match its SHA-256 checksum.")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a pretrained hand landmark model.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pose", action="store_true", help="Download the RTMPose-Hand5 fingertip refiner.")
    args = parser.parse_args()
    destination = args.output or (pose_model_path() if args.pose else model_path())
    try:
        (download_pose_model if args.pose else download_model)(destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model download failed: {exc}\n")
    print(destination)


if __name__ == "__main__":
    main()
