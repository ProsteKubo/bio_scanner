"""Local RTMPose-Hand5 refinement for a single detected hand."""
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image


MODEL_SIZE = 256
MEAN = np.array((123.675, 116.28, 103.53), dtype=np.float32)
STD = np.array((58.395, 57.12, 57.375), dtype=np.float32)


def pose_model_path() -> Path:
    return Path(os.environ.get("BIO_SCANNER_POSE_MODEL", "models/rtmpose-hand.onnx"))


@dataclass(frozen=True)
class HandPose:
    points: np.ndarray
    scores: np.ndarray


class HandPoseRefiner:
    def __init__(self, path: Path):
        import cv2

        cv2.setNumThreads(2)
        self._net = cv2.dnn.readNetFromONNX(str(path))
        self._outputs = ("simcc_x", "simcc_y")
        self._lock = Lock()

    def predict(self, image: Image.Image, points: np.ndarray, *, upright: bool = True) -> HandPose:
        along = points[9] - points[0]
        if upright and np.linalg.norm(along) >= 1:
            up = along / np.linalg.norm(along)
        else:
            up = np.array((0., -1.))
        axes = np.column_stack(((-up[1], up[0]), -up))
        projected = points @ axes
        start, end = projected.min(axis=0), projected.max(axis=0)
        side = max(8., 1.25 * float(max(end - start)))
        origin = axes @ ((start + end) / 2 - side / 2)
        matrix = axes * (side / MODEL_SIZE)
        patch = image.transform(
            (MODEL_SIZE, MODEL_SIZE), Image.Transform.AFFINE,
            (*matrix[0], origin[0], *matrix[1], origin[1]), Image.Resampling.BILINEAR,
        )
        pixels = (np.asarray(patch, dtype=np.float32) - MEAN) / STD
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        with self._lock:
            self._net.setInput(tensor)
            x, y = self._net.forward(self._outputs)
            scores = np.minimum(x[0].max(axis=1), y[0].max(axis=1))
            bins = np.column_stack((x[0].argmax(axis=1), y[0].argmax(axis=1))) / 2
        return HandPose(bins @ matrix.T + origin, scores)
