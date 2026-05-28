"""
Hand detection using the MediaPipe Tasks Hand Landmarker API.

Each detected hand is returned as a dict:
    {
        "lmList"  : [[px, py, pz], ...],   # 21 landmarks, pixel coords
        "world_lm": [[wx, wy, wz], ...],   # 21 landmarks, metres (origin = wrist)
        "bbox"    : (x, y, w, h),          # pixel bounding box
        "center"  : (cx, cy),              # bbox centre
        "type"    : "Left" | "Right",      # handedness as seen in the mirrored image
        "score"   : float,                 # handedness confidence
    }

Requires the hand_landmarker.task model file at config.HAND_LANDMARKER_MODEL.
Download from:
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

from __future__ import annotations
import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    MAX_HANDS,
    HAND_DETECTION_CONFIDENCE,
    HAND_PRESENCE_CONFIDENCE,
    HAND_TRACKING_CONFIDENCE,
    HAND_LANDMARKER_MODEL,
)


class HandDetector:
    def __init__(self):
        if not os.path.exists(HAND_LANDMARKER_MODEL):
            raise FileNotFoundError(
                f"Hand Landmarker model not found: '{HAND_LANDMARKER_MODEL}'\n"
                "Download it from:\n"
                "  https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        base_options = mp_python.BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=HAND_TRACKING_CONFIDENCE,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    # ------------------------------------------------------------------
    def detect(self, bgr_frame: np.ndarray) -> list[dict]:
        """
        Run hand detection on one BGR frame.
        Returns a list of hand dicts (see module docstring).
        """
        h, w = bgr_frame.shape[:2]
        rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(bgr_frame[:, :, ::-1])  # BGR→RGB
        )

        self._timestamp_ms += 1   # monotonically increasing; replaced by real time in main
        result = self._detector.detect_for_video(rgb, self._timestamp_ms)

        hands = []
        for idx, (handedness_list, lms, world_lms) in enumerate(
            zip(result.handedness, result.hand_landmarks, result.hand_world_landmarks)
        ):
            handedness = handedness_list[0]
            # MediaPipe reports chirality as seen in the *un-mirrored* image.
            # Because we mirror the webcam feed the labels are already correct
            # (Right in mirrored view == Right hand).
            hand_type = handedness.category_name   # "Left" or "Right"
            score     = handedness.score

            lm_list   = [[int(lm.x * w), int(lm.y * h), int(lm.z * w)] for lm in lms]
            world_list = [[lm.x, lm.y, lm.z] for lm in world_lms]

            xs = [p[0] for p in lm_list]
            ys = [p[1] for p in lm_list]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            bw, bh = xmax - xmin, ymax - ymin
            bbox   = (xmin, ymin, bw, bh)
            center = (xmin + bw // 2, ymin + bh // 2)

            hands.append({
                "lmList"  : lm_list,
                "world_lm": world_list,
                "bbox"    : bbox,
                "center"  : center,
                "type"    : hand_type,
                "score"   : score,
            })

        return hands

    def set_timestamp(self, ms: int):
        """Call with the real frame timestamp for accurate tracking."""
        self._timestamp_ms = ms

    def close(self):
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
