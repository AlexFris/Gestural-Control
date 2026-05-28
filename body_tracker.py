"""
Assigns stable integer IDs to detected bodies across frames and applies
EMA smoothing to landmark positions.

IDs start at 1 and are recycled when bodies leave the scene.
"""

from __future__ import annotations
import math
import heapq
import time
import numpy as np
from config import (
    TRACKER_MAX_MISSING_FRAMES,
    TRACKER_MISSING_GATE_PX,
    LANDMARK_SMOOTH_TAU_SECS,
    BODY_DEDUP_DISTANCE_PX,
    BODY_DEDUP_MAX_GHOST_AGE,
    BODY_DEDUP_MIN_AGE_DIFF,
)

BODY_BASE_MATCH_DISTANCE_PX = 180   # wider than hands — torso centroid can shift more
BODY_VELOCITY_WEIGHT        = 0.4
_BODY_MAX_V                 = 30    # px/frame velocity cap


def _smooth_lm(stored: np.ndarray, new_lm: list, alpha: float) -> np.ndarray:
    """EMA on x, y, z; visibility kept raw."""
    new_arr = np.array([[p[0], p[1], p[2], p[3]] for p in new_lm], dtype=np.float32)
    blended = stored * (1.0 - alpha) + new_arr * alpha
    # Preserve raw visibility (don't smooth it — thresholds need the real value)
    blended[:, 3] = new_arr[:, 3]
    return blended


class BodyTracker:
    def __init__(self):
        self._frame_idx   = 0
        self._last_time   = 0.0
        self._tracks: dict[int, dict] = {}
        self._free_ids: list[int] = []
        self._next_new_id = 1

    def _alloc_id(self) -> int:
        if self._free_ids:
            return heapq.heappop(self._free_ids)
        id_ = self._next_new_id
        self._next_new_id += 1
        return id_

    def _free_id(self, id_: int):
        heapq.heappush(self._free_ids, id_)

    def update(self, bodies: list[dict]) -> list[dict]:
        self._frame_idx += 1
        now  = time.monotonic()
        dt   = now - self._last_time if self._last_time > 0.0 else 1 / 30.0
        self._last_time = now

        # Time-based EMA alpha: consistent smoothing regardless of FPS
        alpha = max(0.05, min(0.95, 1.0 - math.exp(-dt / LANDMARK_SMOOTH_TAU_SECS)))

        used_ids: set[int] = set()

        for body in bodies:
            cx, cy = body["center"]
            best_id, best_score = None, None

            for tid, track in self._tracks.items():
                if tid in used_ids:
                    continue

                px, py  = track["center"]
                vx, vy  = track["velocity"]
                missing = self._frame_idx - track["last_seen"]

                steps  = min(missing + 1, 3)
                pred_x = px + steps * max(-_BODY_MAX_V, min(vx, _BODY_MAX_V))
                pred_y = py + steps * max(-_BODY_MAX_V, min(vy, _BODY_MAX_V))

                dist  = math.hypot(cx - pred_x, cy - pred_y)
                speed = math.hypot(vx, vy)
                gate  = (BODY_BASE_MATCH_DISTANCE_PX
                         + speed * BODY_VELOCITY_WEIGHT
                         + missing * TRACKER_MISSING_GATE_PX)

                if dist > gate:
                    continue

                age   = self._frame_idx - track["created_at"]
                score = dist - age * 4.0

                if best_score is None or score < best_score:
                    best_id, best_score = tid, score

            raw_lm = body["lmList"]

            if best_id is None:
                best_id = self._alloc_id()
                self._tracks[best_id] = {
                    "center"    : (cx, cy),
                    "velocity"  : (0.0, 0.0),
                    "last_seen" : self._frame_idx,
                    "created_at": self._frame_idx,
                    "smooth_lm" : np.array([[p[0], p[1], p[2], p[3]] for p in raw_lm],
                                            dtype=np.float32),
                }
            else:
                track = self._tracks[best_id]
                px, py = track["center"]
                vx, vy = track["velocity"]
                track["velocity"]  = (0.7 * vx + 0.3 * (cx - px),
                                      0.7 * vy + 0.3 * (cy - py))
                track["center"]    = (cx, cy)
                track["last_seen"] = self._frame_idx
                track["smooth_lm"] = _smooth_lm(track["smooth_lm"], raw_lm, alpha)

            sm = self._tracks[best_id]["smooth_lm"]
            body["lmList"] = [[int(sm[i, 0]), int(sm[i, 1]), int(sm[i, 2]), float(sm[i, 3])]
                               for i in range(len(raw_lm))]

            used_ids.add(best_id)
            body["id"] = best_id

        stale = [
            tid for tid, t in self._tracks.items()
            if self._frame_idx - t["last_seen"] > TRACKER_MAX_MISSING_FRAMES
        ]
        for tid in stale:
            del self._tracks[tid]
            self._free_id(tid)

        self._dedup_ghosts(bodies, used_ids)

        return bodies

    def _dedup_ghosts(self, bodies: list[dict], used_ids: set[int]) -> None:
        """Retire newly-spawned ghost tracks that overlap an older track.

        A track is a ghost candidate if:
          - its age ≤ BODY_DEDUP_MAX_GHOST_AGE frames, AND
          - there is another track at least BODY_DEDUP_MIN_AGE_DIFF frames older
            whose centre is within BODY_DEDUP_DISTANCE_PX.

        The ghost is removed; if it was observed this frame and the survivor
        was not, the observation is transferred so the survivor stays alive.
        """
        track_list = list(self._tracks.items())
        ghost_to_survivor: dict[int, int] = {}

        for i in range(len(track_list)):
            tid_a, ta = track_list[i]
            if tid_a in ghost_to_survivor:
                continue
            age_a = self._frame_idx - ta["created_at"]
            for tid_b, tb in track_list[i + 1:]:
                if tid_b in ghost_to_survivor:
                    continue
                dist = math.hypot(ta["center"][0] - tb["center"][0],
                                  ta["center"][1] - tb["center"][1])
                if dist > BODY_DEDUP_DISTANCE_PX:
                    continue
                age_b = self._frame_idx - tb["created_at"]
                if abs(age_a - age_b) < BODY_DEDUP_MIN_AGE_DIFF:
                    continue
                if age_a < age_b and age_a <= BODY_DEDUP_MAX_GHOST_AGE:
                    ghost_to_survivor[tid_a] = tid_b
                    break
                elif age_b < age_a and age_b <= BODY_DEDUP_MAX_GHOST_AGE:
                    ghost_to_survivor[tid_b] = tid_a

        for ghost_id, survivor_id in ghost_to_survivor.items():
            if ghost_id not in self._tracks:
                continue
            ghost    = self._tracks[ghost_id]
            survivor = self._tracks[survivor_id]

            # Transfer the fresh detection to the survivor so it doesn't go stale
            if ghost_id in used_ids and survivor_id not in used_ids:
                survivor["last_seen"] = self._frame_idx
                # Gently pull survivor centre toward the observed position
                sx, sy = survivor["center"]
                gx, gy = ghost["center"]
                survivor["center"] = (round(0.7 * sx + 0.3 * gx),
                                      round(0.7 * sy + 0.3 * gy))

            # Re-point any body dict that received the ghost's ID
            sm = survivor["smooth_lm"]
            for body in bodies:
                if body.get("id") == ghost_id:
                    body["id"] = survivor_id
                    body["lmList"] = [
                        [int(sm[k, 0]), int(sm[k, 1]), int(sm[k, 2]), float(sm[k, 3])]
                        for k in range(len(body["lmList"]))
                    ]

            del self._tracks[ghost_id]
            self._free_id(ghost_id)
