"""Hand landmark extraction and feature normalisation shared by training,
evaluation and the webcam interpreter.

Uses the MediaPipe Tasks HandLandmarker, the same model the browser demo runs.
The landmark model was trained on features from the older mp.solutions.hands
API; on an independent test set both give the same accuracy
(see src/models/evaluate_external.py).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
TASK_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# The training data is dominated by one hand. MediaPipe Tasks labels that hand
# "Right" on unmirrored camera images, so "Left" hands are mirrored to match.
CANONICAL_HAND = "Right"


def ensure_task_model() -> Path:
    if not TASK_PATH.exists():
        TASK_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MediaPipe hand landmarker model…")
        urllib.request.urlretrieve(TASK_URL, TASK_PATH)
    return TASK_PATH


def create_landmarker(video: bool = False, min_confidence: float = 0.5):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
    options = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ensure_task_model())),
        running_mode=mode,
        num_hands=1,
        min_hand_detection_confidence=min_confidence,
        min_hand_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )
    return vision.HandLandmarker.create_from_options(options), mp


def normalise(landmarks, handedness: str | None = None, mirror_to_canonical: bool = True) -> np.ndarray:
    """21x3 normalised image landmarks -> 63 features.

    Mirrors non-canonical hands, makes coordinates relative to the wrist and
    scales by the largest wrist-to-landmark distance (same as training).
    """
    c = np.asarray(landmarks, dtype=np.float32).reshape(21, 3).copy()
    if mirror_to_canonical and handedness is not None and handedness != CANONICAL_HAND:
        c[:, 0] = 1.0 - c[:, 0]
    c -= c[0]
    d = float(np.linalg.norm(c, axis=1).max())
    if d > 0:
        c /= d
    return c.flatten()


def detect(landmarker, mp, rgb: np.ndarray, timestamp_ms: int | None = None):
    """Run the landmarker on an RGB uint8 array.

    Returns (landmarks 21x3 list, handedness label) or (None, None).
    """
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = (landmarker.detect_for_video(image, timestamp_ms) if timestamp_ms is not None
              else landmarker.detect(image))
    if not result.hand_landmarks:
        return None, None
    lm = [[p.x, p.y, p.z] for p in result.hand_landmarks[0]]
    return lm, result.handedness[0][0].category_name


# Pairs of landmark indices for drawing the hand skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


# ---------------------------------------------------------------------------
# Compatibility layer for scripts written against the removed mp.solutions API
# ---------------------------------------------------------------------------

class _Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Hand:
    def __init__(self, lm):
        self.landmark = [_Point(*p) for p in lm]


class _Result:
    def __init__(self, lm):
        self.multi_hand_landmarks = [_Hand(lm)] if lm is not None else None


class LegacyHands:
    """Drop-in replacement for mp.solutions.hands.Hands(...).process(rgb)."""

    def __init__(self, static_image_mode=True, min_detection_confidence=0.5, **_):
        self._video = not static_image_mode
        self._lm, self._mp = create_landmarker(video=self._video, min_confidence=min_detection_confidence)
        self._t = 0

    def process(self, rgb):
        self._t += 33
        lm, _ = detect(self._lm, self._mp, rgb, self._t if self._video else None)
        return _Result(lm)

    def close(self):
        self._lm.close()


def draw_landmarks(frame, hand, *_):
    """Replacement for mp.solutions.drawing_utils.draw_landmarks (BGR frame)."""
    import cv2
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in hand.landmark]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 2)
    for p in pts:
        cv2.circle(frame, p, 3, (255, 255, 255), -1)
