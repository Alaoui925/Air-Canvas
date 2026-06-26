import os
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_MODEL_FILENAME = "hand_landmarker.task"


def _ensure_model(model_dir: str) -> str:
    """Download the hand-landmarker model on first run and cache it."""
    model_path = os.path.join(model_dir, _MODEL_FILENAME)
    if os.path.isfile(model_path):
        return model_path

    print("Downloading hand-landmarker model (~15 MB) ...")
    try:
        urllib.request.urlretrieve(_MODEL_URL, model_path)
        print("Model downloaded.")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download model from {_MODEL_URL}"
        ) from exc
    return model_path


class HandTracker:
    """Wraps MediaPipe HandLandmarker for real-time hand tracking.

    The model file is downloaded automatically on the first run and
    cached next to the script.
    """

    def __init__(self, max_hands: int = 1,
                 detection_confidence: float = 0.7,
                 tracking_confidence: float = 0.5):
        script_dir = Path(__file__).resolve().parent
        model_path = _ensure_model(str(script_dir))

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._result: HandLandmarkerResult | None = None

        # Hand skeleton connections for debug drawing
        self._connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_hands(self, frame_bgr):
        """Detect hands in a BGR frame.

        Returns the (unmodified) frame for convenient chaining.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._result = self._landmarker.detect(mp_image)
        return frame_bgr

    def get_landmarks(self):
        """Return the first detected hand's normalized landmarks, or *None*."""
        if self._result and self._result.hand_landmarks:
            return self._result.hand_landmarks[0]
        return None

    def draw_landmarks(self, frame_bgr):
        """Render the hand skeleton on the frame (debug visualisation)."""
        if not (self._result and self._result.hand_landmarks):
            return

        h, w = frame_bgr.shape[:2]

        for hand_landmarks in self._result.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for conn in self._connections:
                cv2.line(frame_bgr, pts[conn.start], pts[conn.end],
                         (0, 255, 0), 1, cv2.LINE_AA)

            for pt in pts:
                cv2.circle(frame_bgr, pt, 3, (0, 0, 255), -1)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_fingertip(hand_landmarks, landmark_id: int,
                      frame_width: int, frame_height: int):
        """Get pixel (x, y) of a fingertip from *normalized* landmarks."""
        lm = hand_landmarks[landmark_id]
        return int(lm.x * frame_width), int(lm.y * frame_height)

    @staticmethod
    def get_fingers_up(hand_landmarks):
        """Return ``[thumb, index, middle, ring, pinky]`` with 1 = up, 0 = down.

        A finger is considered "up" when the tip has a smaller *y* than
        the PIP joint (i.e. it points upward on screen).
        """
        fingers = []

        # Thumb: tip x > IP x  (rough heuristic that works for right hand)
        fingers.append(1 if hand_landmarks[4].x > hand_landmarks[3].x else 0)

        for tip_id, pip_id in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            fingers.append(
                1 if hand_landmarks[tip_id].y < hand_landmarks[pip_id].y else 0
            )

        return fingers
