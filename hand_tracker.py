"""
Assigns stable integer IDs to detected hands across frames and applies
EMA smoothing to landmark positions so the overlay doesn't jump.
"""

from __future__ import annotations
import math
import time
import numpy as np
from config import (
    TRACKER_BASE_MATCH_DISTANCE_PX,
    TRACKER_MAX_MISSING_FRAMES,
    TRACKER_VELOCITY_WEIGHT,
    TRACKER_MISSING_GATE_PX,
    LANDMARK_SMOOTH_TAU_SECS,
)

_HAND_MAX_V = 80   # px/frame velocity cap for prediction (higher = tolerates faster motion)


def _smooth_lm(stored: np.ndarray, new_lm: list, alpha: float) -> np.ndarray:
    """EMA blend: stored * (1-alpha) + new * alpha, coords only (not visibility)."""
    new_arr = np.array([[p[0], p[1], p[2]] for p in new_lm], dtype=np.float32)
    return stored * (1.0 - alpha) + new_arr * alpha


class HandTracker:
    def __init__(self):
        self._next_id    = 0
        self._frame_idx  = 0
        self._last_time  = 0.0
        self._tracks: dict[int, dict] = {}

    def update(self, hands: list[dict]) -> list[dict]:
        self._frame_idx += 1
        now  = time.monotonic()
        dt   = now - self._last_time if self._last_time > 0.0 else 1 / 30.0
        self._last_time = now

        # Time-based EMA alpha: consistent smoothing regardless of FPS
        alpha = max(0.05, min(0.95, 1.0 - math.exp(-dt / LANDMARK_SMOOTH_TAU_SECS)))

        used_ids: set[int] = set()

        for hand in hands:
            cx, cy    = hand["center"]
            hand_type = hand.get("type")
            best_id, best_score = None, None

            for tid, track in self._tracks.items():
                if tid in used_ids:
                    continue

                if track["hand_type"] and hand_type and track["hand_type"] != hand_type:
                    continue

                px, py   = track["center"]
                vx, vy   = track["velocity"]
                missing  = self._frame_idx - track["last_seen"]  # 0 = seen last frame

                # Extend prediction over missed frames (capped to avoid overshoot)
                steps  = min(missing + 1, 3)
                pred_x = px + steps * max(-_HAND_MAX_V, min(vx, _HAND_MAX_V))
                pred_y = py + steps * max(-_HAND_MAX_V, min(vy, _HAND_MAX_V))

                dist  = math.hypot(cx - pred_x, cy - pred_y)
                speed = math.hypot(vx, vy)
                # Gate widens for each frame the track was absent (occlusion tolerance)
                gate  = (TRACKER_BASE_MATCH_DISTANCE_PX
                         + speed * TRACKER_VELOCITY_WEIGHT
                         + missing * TRACKER_MISSING_GATE_PX)

                if dist > gate and not track["locked"]:
                    continue

                age   = self._frame_idx - track["created_at"]
                score = dist - age * 4.0
                if track["locked"]:
                    score -= 1000.0

                if best_score is None or score < best_score:
                    best_id, best_score = tid, score

            raw_lm = hand["lmList"]

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                self._tracks[best_id] = {
                    "center"    : (cx, cy),
                    "velocity"  : (0.0, 0.0),
                    "hand_type" : hand_type,
                    "last_seen" : self._frame_idx,
                    "created_at": self._frame_idx,
                    "locked"    : False,
                    "smooth_lm" : np.array([[p[0], p[1], p[2]] for p in raw_lm],
                                            dtype=np.float32),
                }
            else:
                track = self._tracks[best_id]
                px, py = track["center"]
                vx, vy = track["velocity"]
                track["velocity"]  = (0.7 * vx + 0.3 * (cx - px),
                                      0.7 * vy + 0.3 * (cy - py))
                track["center"]    = (cx, cy)
                track["hand_type"] = hand_type
                track["last_seen"] = self._frame_idx
                track["smooth_lm"] = _smooth_lm(track["smooth_lm"], raw_lm, alpha)

            sm = self._tracks[best_id]["smooth_lm"]
            hand["lmList"] = [[int(sm[i, 0]), int(sm[i, 1]), int(sm[i, 2])]
                               for i in range(len(raw_lm))]

            used_ids.add(best_id)
            hand["id"] = best_id

        self._tracks = {
            tid: t for tid, t in self._tracks.items()
            if self._frame_idx - t["last_seen"] <= TRACKER_MAX_MISSING_FRAMES
        }

        return hands

    def lock(self, track_id: int):
        if track_id in self._tracks:
            self._tracks[track_id]["locked"] = True

    def unlock(self, track_id: int):
        if track_id in self._tracks:
            self._tracks[track_id]["locked"] = False

    def unlock_all(self):
        for t in self._tracks.values():
            t["locked"] = False
