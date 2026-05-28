"""
Body (pose) detection using the MediaPipe Tasks PoseLandmarker API.

Natively supports up to MAX_PEOPLE bodies in a single detector pass.

Each detected body is returned as a dict:
    {
        "lmList" : [[px, py, pz, visibility], ...],  # 33 landmarks, pixel coords
        "bbox"   : (x, y, w, h),
        "center" : (cx, cy),
        "left_wrist"     : (px, py) | None,
        "right_wrist"    : (px, py) | None,
        "left_elbow"     : (px, py) | None,
        "right_elbow"    : (px, py) | None,
        "left_shoulder"  : (px, py) | None,
        "right_shoulder" : (px, py) | None,
    }

Requires pose_landmarker_lite.task in the project root.
Download from:
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
"""

from __future__ import annotations
import math
import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    MAX_PEOPLE,
    POSE_DETECTION_CONFIDENCE,
    POSE_TRACKING_CONFIDENCE,
    POSE_LANDMARKER_MODEL,
    BODY_DEDUP_DISTANCE_PX,
)

VISIBILITY_THRESHOLD = 0.5


def _dedup_same_frame(bodies: list[dict]) -> list[dict]:
    """Drop duplicate detections of the same person within a single frame.

    When two centres are within BODY_DEDUP_DISTANCE_PX, keep whichever
    detection has more visible landmarks (higher total visibility sum).
    """
    kept = [True] * len(bodies)
    for i in range(len(bodies)):
        if not kept[i]:
            continue
        ci = bodies[i]["center"]
        for j in range(i + 1, len(bodies)):
            if not kept[j]:
                continue
            cj = bodies[j]["center"]
            if math.hypot(ci[0] - cj[0], ci[1] - cj[1]) > BODY_DEDUP_DISTANCE_PX:
                continue
            vis_i = sum(p[3] for p in bodies[i]["lmList"])
            vis_j = sum(p[3] for p in bodies[j]["lmList"])
            if vis_i >= vis_j:
                kept[j] = False
            else:
                kept[i] = False
                break
    return [b for b, k in zip(bodies, kept) if k]

# Pose landmark indices (MediaPipe standard numbering)
_WRIST_L    = 15
_WRIST_R    = 16
_ELBOW_L    = 13
_ELBOW_R    = 14
_SHOULDER_L = 11
_SHOULDER_R = 12


def _to_px(lm, w: int, h: int):
    vis = lm.visibility if hasattr(lm, 'visibility') else 1.0
    if vis < VISIBILITY_THRESHOLD:
        return None
    return int(lm.x * w), int(lm.y * h)


class BodyDetector:
    def __init__(self):
        if not os.path.exists(POSE_LANDMARKER_MODEL):
            raise FileNotFoundError(
                f"Pose Landmarker model not found: '{POSE_LANDMARKER_MODEL}'\n"
                "Download it from:\n"
                "  https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )

        base_options = mp_python.BaseOptions(model_asset_path=POSE_LANDMARKER_MODEL)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=MAX_PEOPLE,
            min_pose_detection_confidence=POSE_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=POSE_DETECTION_CONFIDENCE,
            min_tracking_confidence=POSE_TRACKING_CONFIDENCE,
        )
        self._detector = mp_vision.PoseLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, bgr_frame: np.ndarray) -> list[dict]:
        h, w = bgr_frame.shape[:2]
        rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(bgr_frame[:, :, ::-1])
        )

        self._timestamp_ms += 1
        result = self._detector.detect_for_video(rgb, self._timestamp_ms)

        bodies = []
        for lms in result.pose_landmarks:
            lm_list = [
                [int(lm.x * w), int(lm.y * h), int(lm.z * w),
                 lm.visibility if hasattr(lm, 'visibility') else 1.0]
                for lm in lms
            ]

            visible_pts = [(p[0], p[1]) for p in lm_list if p[3] >= VISIBILITY_THRESHOLD]
            if not visible_pts:
                continue

            xs = [p[0] for p in visible_pts]
            ys = [p[1] for p in visible_pts]
            xmin = max(0, min(xs));  xmax = min(w, max(xs))
            ymin = max(0, min(ys));  ymax = min(h, max(ys))
            bw, bh = xmax - xmin, ymax - ymin
            bbox   = (xmin, ymin, bw, bh)
            center = (xmin + bw // 2, ymin + bh // 2)

            bodies.append({
                "lmList"         : lm_list,
                "bbox"           : bbox,
                "center"         : center,
                "left_wrist"     : _to_px(lms[_WRIST_L],    w, h),
                "right_wrist"    : _to_px(lms[_WRIST_R],    w, h),
                "left_elbow"     : _to_px(lms[_ELBOW_L],    w, h),
                "right_elbow"    : _to_px(lms[_ELBOW_R],    w, h),
                "left_shoulder"  : _to_px(lms[_SHOULDER_L], w, h),
                "right_shoulder" : _to_px(lms[_SHOULDER_R], w, h),
            })

        if len(bodies) > 1:
            bodies = _dedup_same_frame(bodies)
        return bodies

    def set_timestamp(self, ms: int):
        self._timestamp_ms = ms

    def close(self):
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
