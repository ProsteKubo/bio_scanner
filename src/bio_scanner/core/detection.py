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
FALLBACK_DETECTION_CONFIDENCE = 0.1
FALLBACK_PRESENCE_CONFIDENCE = 0.1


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
                f"Hand model missing: {path}. Run python -m bio_scanner.datasets.download_model."
            )

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._vision = vision
        self._base_options = BaseOptions
        self._path = path
        device = os.environ.get("BIO_SCANNER_DEVICE", "cpu").lower()
        if device not in {"cpu", "gpu"}:
            raise ValueError("BIO_SCANNER_DEVICE must be cpu or gpu")
        self._delegate = self._base_options.Delegate.GPU if device == "gpu" else self._base_options.Delegate.CPU
        self._lock = Lock()
        self.profile = DetectionProfile(detection_confidence, presence_confidence, tiled)
        self._max_hands = max_hands
        self._fallback_landmarker = None
        self._landmarker = self._create_landmarker(detection_confidence, presence_confidence)

    def _create_landmarker(self, detection_confidence: float, presence_confidence: float):
        options = self._vision.HandLandmarkerOptions(
            base_options=self._base_options(
                model_asset_path=str(self._path), delegate=self._delegate,
            ),
            running_mode=self._vision.RunningMode.IMAGE,
            num_hands=self._max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
        )
        return self._vision.HandLandmarker.create_from_options(options)

    @classmethod
    def for_profile(cls, path: Path, profile: str):
        settings = PROFILES[profile]
        return cls(
            path, detection_confidence=settings.detection_confidence,
            presence_confidence=settings.presence_confidence, tiled=settings.tiled,
        )

    def _detect_with(self, image: Image.Image, landmarker) -> list[DetectedHand]:
        frame = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.asarray(image))
        with self._lock:
            result = landmarker.detect(frame)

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

    def detect_view(self, image: Image.Image) -> list[DetectedHand]:
        return self._detect_with(image, self._landmarker)

    def detect_view_fallback(self, image: Image.Image) -> list[DetectedHand]:
        if self._fallback_landmarker is None:
            with self._lock:
                if self._fallback_landmarker is None:
                    self._fallback_landmarker = self._create_landmarker(
                        FALLBACK_DETECTION_CONFIDENCE, FALLBACK_PRESENCE_CONFIDENCE,
                    )
        return self._detect_with(image, self._fallback_landmarker)

    def detect(self, image: Image.Image) -> list[DetectedHand]:
        hands = self.detect_view(image)
        if not self.profile.tiled or min(image.size) < 96 or len(hands) >= self._max_hands:
            return hands

        width, height = image.size
        tile_width, tile_height = round(width * 0.45), round(height * 0.45)
        tiles = []
        for row in range(3):
            for column in range(3):
                left = round(column * (width - tile_width) / 2)
                top = round(row * (height - tile_height) / 2)
                tiles.append((left, top, left + tile_width, top + tile_height, f"Tile {row + 1}, {column + 1}"))
        self.detect_tiles(image, tiles, hands)
        if not hands:
            # A large, extended hand can straddle every square tile. Preserve its long axis.
            bands = [(0, 0, width, (height + 1) // 2, "Upper half"),
                     (0, height // 2, width, height, "Lower half"),
                     (0, 0, (width + 1) // 2, height, "Left half"),
                     (width // 2, 0, width, height, "Right half")]
            self.detect_tiles(image, bands, hands)
        if not hands:
            tile_width, tile_height = round(width * 0.68), round(height * 0.54)
            focused = [
                (round(width * left), round(height * top),
                 round(width * left) + tile_width, round(height * top) + tile_height,
                 "focused tile")
                for top in (0.30, 0.40)
                for left in (0.10, 0.20)
            ]
            if min(tile_width, tile_height) >= 96:
                self.detect_tiles(image, focused, hands, relaxed=True)
        if not hands:
            hands.extend(
                replace(hand, source="Relaxed full frame")
                for hand in self.detect_view_fallback(image)
                if not collapsed_fingers(hand, image.size)
            )
        return hands

    def detect_tiles(self, image, tiles, hands, *, relaxed: bool = False):
        width, height = image.size
        detect_view = self.detect_view_fallback if relaxed else self.detect_view
        for left, top, right, bottom, label in tiles:
            tile_width, tile_height = right - left, bottom - top
            for hand in detect_view(image.crop((left, top, right, bottom))):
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
                source = f"Relaxed {label}" if relaxed else label
                candidate = replace(hand, landmarks=points, source=source)
                if relaxed and collapsed_fingers(candidate, image.size):
                    continue
                if not any(same_hand(candidate, existing) for existing in hands):
                    hands.append(candidate)
                    if len(hands) >= self._max_hands:
                        return

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()
            if self._fallback_landmarker is not None:
                self._fallback_landmarker.close()


FINGER_JOINTS = ((5, 9, 13, 17), (6, 10, 14, 18), (7, 11, 15, 19), (8, 12, 16, 20))
MIN_FINGER_SPREAD = 0.25


def collapsed_fingers(hand: DetectedHand, size: tuple[int, int]) -> bool:
    """Flag a skeleton whose four finger chains lie on top of each other.

    The 0.10-confidence fallback can return every finger stacked on one digit. A real hand
    spreads the same joint of neighboring fingers over most of the palm length; a hand seen
    edge-on can also collapse, but then no fingertip pad faces the camera either.
    """
    width, height = size
    points = [(x * width, y * height) for x, y in hand.landmarks]
    palm = hypot(points[9][0] - points[0][0], points[9][1] - points[0][1])
    if palm <= 0:
        return True
    spreads = sorted(
        max(hypot(points[a][0] - points[b][0], points[a][1] - points[b][1]) for a in level for b in level)
        for level in FINGER_JOINTS
    )
    return (spreads[1] + spreads[2]) / 2 < MIN_FINGER_SPREAD * palm


def same_hand(first: DetectedHand, second: DetectedHand) -> bool:
    def palm_span(hand: DetectedHand) -> float:
        index, little = hand.landmarks[5], hand.landmarks[17]
        return hypot(index[0] - little[0], index[1] - little[1])

    distance = max(
        hypot(first.landmarks[i][0] - second.landmarks[i][0], first.landmarks[i][1] - second.landmarks[i][1])
        for i in (0, 5, 9, 17)
    )
    return distance < 0.65 * max(palm_span(first), palm_span(second))
