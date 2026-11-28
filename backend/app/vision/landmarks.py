"""MediaPipe Holistic landmark extraction (pose + both hands). Face mesh is not used."""
from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ml.features import HAND_DIM, POSE_DIM, RAW_DIM  # noqa: E402

try:
    import mediapipe as mp  # noqa: E402

    _holistic = mp.solutions.holistic
    MEDIAPIPE_ERROR = None
except Exception as exc:  # pragma: no cover - reported on the status page
    mp = None
    _holistic = None
    MEDIAPIPE_ERROR = f"{type(exc).__name__}: {exc}"


def mediapipe_version():
    return getattr(mp, "__version__", None) if mp else None


@dataclass
class FrameLandmarks:
    raw: np.ndarray  # (258,)
    pose: list | None
    left_hand: list | None
    right_hand: list | None
    aspect: float | None = None  # image height / width of the frame these landmarks came from

    @property
    def any_hand(self) -> bool:
        return self.left_hand is not None or self.right_hand is not None

    def to_overlay(self, digits: int = 4) -> dict:
        """Compact 2-D landmarks for drawing on the client."""
        def r(points, n):
            return None if points is None else [[round(p[0], digits), round(p[1], digits)] + ([round(p[3], 2)] if n == 4 else [])
                                                 for p in points]
        return {"pose": r(self.pose, 4), "left_hand": r(self.left_hand, 3), "right_hand": r(self.right_hand, 3)}


class LandmarkExtractor:
    """Stateful (tracking) extractor. Use one instance per video stream; not thread-safe."""

    def __init__(self, model_complexity: int = 1, min_detection: float = 0.5, min_tracking: float = 0.5,
                 static_image_mode: bool = False):
        if _holistic is None:
            raise RuntimeError(f"MediaPipe unavailable: {MEDIAPIPE_ERROR}")
        self._h = _holistic.Holistic(
            static_image_mode=static_image_mode, model_complexity=model_complexity, smooth_landmarks=True,
            enable_segmentation=False, refine_face_landmarks=False,
            min_detection_confidence=min_detection, min_tracking_confidence=min_tracking,
        )

    def process_bgr(self, frame_bgr: np.ndarray) -> FrameLandmarks:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._h.process(rgb)
        raw = np.zeros(RAW_DIM, np.float32)
        pose = lh = rh = None
        if res.pose_landmarks:
            pose = [[l.x, l.y, l.z, l.visibility] for l in res.pose_landmarks.landmark]
            raw[:POSE_DIM] = np.asarray(pose, np.float32).ravel()
        if res.left_hand_landmarks:
            lh = [[l.x, l.y, l.z] for l in res.left_hand_landmarks.landmark]
            raw[POSE_DIM:POSE_DIM + HAND_DIM] = np.asarray(lh, np.float32).ravel()
        if res.right_hand_landmarks:
            rh = [[l.x, l.y, l.z] for l in res.right_hand_landmarks.landmark]
            raw[POSE_DIM + HAND_DIM:] = np.asarray(rh, np.float32).ravel()
        h, w = frame_bgr.shape[:2]
        return FrameLandmarks(raw, pose, lh, rh, aspect=h / w if w else None)

    def process_jpeg(self, data: bytes) -> FrameLandmarks | None:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return self.process_bgr(frame)

    def close(self):
        try:
            self._h.close()
        except Exception:
            pass
