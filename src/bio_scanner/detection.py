import os
from dataclasses import dataclass, replace
from math import hypot
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np
from PIL import Image


DEFAULT_MODEL = Path("models/hand_landmarker.task")
DEFAULT_DETECTION_CONFIDENCE = 0.5
DEFAULT_PRESENCE_CONFIDENCE = 0.5


@dataclass(frozen=True)
class DetectedHand:
    landmarks: tuple[tuple[float, float], ...]
    handedness: str | None = None
    handedness_score: float | None = None
    source: str = "full view"
    world_landmarks: tuple[tuple[float, float, float], ...] | None = None


class HandDetector(Protocol):
    def detect(self, image: Image.Image) -> list[DetectedHand]: ...


@dataclass(frozen=True)
class DetectionProfile:
    detection_confidence: float
    presence_confidence: float
    tiled: bool = False


PROFILES = {
    "baseline": DetectionProfile(0.50, 0.50),
    "full-frame": DetectionProfile(0.20, 0.50),
    "balanced": DetectionProfile(0.20, 0.50, tiled=True),
}
DEFAULT_PROFILE = "balanced"


def model_path() -> Path:
    return Path(os.environ.get("BIO_SCANNER_MODEL", str(DEFAULT_MODEL)))


class MediaPipeDetector:
    def __init__(
        self, path: Path, max_hands: int = 8, *,
        detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
        presence_confidence: float = DEFAULT_PRESENCE_CONFIDENCE, tiled: bool = False,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Hand model missing: {path}. Run python -m bio_scanner.download_model."
            )

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._lock = Lock()
        self.profile = DetectionProfile(detection_confidence, presence_confidence, tiled)
        self._max_hands = max_hands
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    @classmethod
    def for_profile(cls, path: Path, profile: str):
        settings = PROFILES[profile]
        return cls(
            path, detection_confidence=settings.detection_confidence,
            presence_confidence=settings.presence_confidence, tiled=settings.tiled,
        )

    def detect_view(self, image: Image.Image) -> list[DetectedHand]:
        frame = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.asarray(image))
        with self._lock:
            result = self._landmarker.detect(frame)

        hands = []
        for points, categories, world in zip(
            result.hand_landmarks, result.handedness, result.hand_world_landmarks, strict=True,
        ):
            category = categories[0] if categories else None
            hands.append(
                DetectedHand(
                    landmarks=tuple((point.x, point.y) for point in points),
                    handedness=category.category_name if category else None,
                    handedness_score=category.score if category else None,
                    world_landmarks=tuple((point.x, point.y, point.z) for point in world),
                )
            )
        return hands

    def detect(self, image: Image.Image) -> list[DetectedHand]:
        hands = self.detect_view(image)
        if not self.profile.tiled or min(image.size) < 96 or len(hands) >= self._max_hands:
            return hands

        width, height = image.size
        tile_width, tile_height = round(width * 0.45), round(height * 0.45)
        for tile in range(9):
            row, column = divmod(tile, 3)
            left = round(column * (width - tile_width) / 2)
            top = round(row * (height - tile_height) / 2)
            right, bottom = left + tile_width, top + tile_height
            for hand in self.detect_view(image.crop((left, top, right, bottom))):
                # Avoid treating a hand severed by an interior crop edge as a new hand.
                if any(
                    (left and x < 0.015) or (top and y < 0.015)
                    or (right < width and x > 0.985) or (bottom < height and y > 0.985)
                    for x, y in hand.landmarks
                ):
                    continue
                points = tuple(
                    ((left + x * tile_width) / width, (top + y * tile_height) / height)
                    for x, y in hand.landmarks
                )
                candidate = replace(hand, landmarks=points, source=f"Tile {row + 1}, {column + 1}")
                if not any(same_hand(candidate, existing) for existing in hands):
                    hands.append(candidate)
                    if len(hands) >= self._max_hands:
                        return hands
        return hands

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()


def same_hand(first: DetectedHand, second: DetectedHand) -> bool:
    def palm_span(hand: DetectedHand) -> float:
        index, little = hand.landmarks[5], hand.landmarks[17]
        return hypot(index[0] - little[0], index[1] - little[1])

    distance = max(
        hypot(first.landmarks[i][0] - second.landmarks[i][0], first.landmarks[i][1] - second.landmarks[i][1])
        for i in (0, 5, 9, 17)
    )
    return distance < 0.65 * max(palm_span(first), palm_span(second))
