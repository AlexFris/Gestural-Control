"""
Per-body facing estimation from MediaPipe pose landmarks.

HEAD FACING  (yaw)  — is the person's head oriented toward the camera?
  Uses nose position relative to both ears.  When facing forward the nose
  sits roughly halfway between the two ear landmarks.

BODY FACING  (shoulders) — is the person's torso oriented toward the camera?
  Uses the signed horizontal separation of left/right shoulders (lm 11, 12).
  In the mirrored webcam feed the right shoulder (lm 12) sits to the right
  of the left shoulder (lm 11) when the person faces the camera, and to the
  left when they face away.  Normalised by the true shoulder distance so the
  score is scale-invariant.

Both states are independently thresholded and debounced with counter-based
hysteresis so they don't flicker frame to frame.

Results are written directly into each body dict:
    body["head_facing"]      : bool
    body["head_facing_conf"] : float  0–1
    body["body_facing"]      : bool
    body["body_facing_conf"] : float  0–1

No extra model file required.
"""

from __future__ import annotations
import math

# ---------- Pose landmark indices -------------------------------------------
_NOSE       = 0
_EAR_L      = 7
_EAR_R      = 8
_SHOULDER_L = 11
_SHOULDER_R = 12

_VIS      = 0.45   # minimum visibility for body landmarks
_VIS_FACE = 0.10   # ears/nose are estimated by the pose model even when occluded


# ---------- Per-body hysteresis state ---------------------------------------
class _BodyGazeState:
    """Debounce head/body facing transitions to avoid flickering."""
    FRAMES_ON  = 5
    FRAMES_OFF = 8

    def __init__(self):
        self.head_facing = False
        self.body_facing = False
        self._hf_on = 0;  self._hf_off = 0
        self._bf_on = 0;  self._bf_off = 0

    def update(self, head_conf: float, body_conf: float,
               head_thresh: float, body_thresh: float):
        self.head_facing = self._debounce(self.head_facing,
                                          head_conf >= head_thresh, "_hf")
        self.body_facing = self._debounce(self.body_facing,
                                          body_conf >= body_thresh, "_bf")

    def _debounce(self, current: bool, signal: bool, prefix: str) -> bool:
        on_attr  = prefix + "_on"
        off_attr = prefix + "_off"
        if signal:
            setattr(self, on_attr,  getattr(self, on_attr)  + 1)
            setattr(self, off_attr, 0)
            if not current and getattr(self, on_attr) >= self.FRAMES_ON:
                return True
        else:
            setattr(self, off_attr, getattr(self, off_attr) + 1)
            setattr(self, on_attr,  0)
            if current and getattr(self, off_attr) >= self.FRAMES_OFF:
                return False
        return current


# ---------- Geometry helpers -------------------------------------------------

def _lm(lm_list: list, idx: int, vis_thresh: float = _VIS):
    """Return (x, y, visibility) or None if landmark is absent or low-visibility."""
    if idx >= len(lm_list):
        return None
    p = lm_list[idx]
    vis = p[3] if len(p) > 3 else 1.0
    return (p[0], p[1], vis) if vis >= vis_thresh else None


def _head_facing_conf(lm_list: list) -> float:
    """
    0–1 score of how directly the person's head faces the camera.
    1.0 = nose perfectly centred between ears (fully frontal).
    0.0 = nose at or beyond one ear (fully sideways).

    Ears use a low visibility threshold because the pose model estimates
    their positions even when they are occluded by the front of the face.
    """
    nose  = _lm(lm_list, _NOSE,  _VIS_FACE)
    ear_l = _lm(lm_list, _EAR_L, _VIS_FACE)
    ear_r = _lm(lm_list, _EAR_R, _VIS_FACE)

    if nose is None:
        return 0.0

    if ear_l is not None and ear_r is not None:
        x_min = min(ear_l[0], ear_r[0])
        x_max = max(ear_l[0], ear_r[0])
        span  = x_max - x_min
        if span < 12:
            return 0.5   # ears too close — ambiguous, assume roughly facing
        t = (nose[0] - x_min) / span   # 0 = at one ear, 1 = at the other
        return max(0.0, 1.0 - 2.0 * abs(t - 0.5) / 0.45)

    elif ear_l is not None or ear_r is not None:
        return 0.35   # one ear visible → roughly 45° turn

    return 0.0


def _body_facing_conf(lm_list: list) -> float:
    """
    0–1 score of how directly the person's torso faces the camera.

    In the mirrored webcam feed:
      1.0  right shoulder right of left  → fully frontal
      0.5  shoulders at equal x          → side-on
      0.0  right shoulder left of left   → fully facing away

    Normalised by the straight-line shoulder distance so it is
    scale-invariant and handles slight shoulder tilt naturally.
    """
    sh_l = _lm(lm_list, _SHOULDER_L)
    sh_r = _lm(lm_list, _SHOULDER_R)

    if sh_l is None or sh_r is None:
        return 0.0

    # MediaPipe assigns lm_11/12 anatomically from the training-data camera
    # perspective: in both raw and pre-flipped (mirrored) frames lm_11 (left
    # shoulder) sits at HIGH x and lm_12 (right) at LOW x when the person
    # faces the camera.  So "facing" means sh_l.x > sh_r.x → use sh_l - sh_r.
    dx   = sh_l[0] - sh_r[0]
    dy   = sh_l[1] - sh_r[1]
    dist = math.hypot(dx, dy)
    if dist < 10:
        return 0.0   # shoulders too close to measure reliably

    # Returns -1..+1: +1 = fully frontal, 0 = side-on, -1 = fully facing away
    return dx / dist


# ---------- Public detector class --------------------------------------------

class GazeDetector:
    """
    Call detect(bodies) each frame.  Results are written into each body dict.
    """

    HEAD_FACING_THRESHOLD = 0.45
    BODY_FACING_THRESHOLD = 0.25   # on the -1..+1 scale: roughly 75° from frontal

    def __init__(self):
        self._states: dict[int, _BodyGazeState] = {}

    def detect(self, bodies: list[dict]) -> None:
        """Mutates each body dict in-place, adding head_facing/body_facing keys."""
        seen_ids: set[int] = set()

        for body in bodies:
            bid = body.get("id")
            lm  = body.get("lmList", [])

            hf_conf = _head_facing_conf(lm)
            bf_conf = _body_facing_conf(lm)

            if bid is not None:
                seen_ids.add(bid)
                if bid not in self._states:
                    self._states[bid] = _BodyGazeState()
                self._states[bid].update(hf_conf, bf_conf,
                                         self.HEAD_FACING_THRESHOLD,
                                         self.BODY_FACING_THRESHOLD)
                body["head_facing"] = self._states[bid].head_facing
                body["body_facing"] = self._states[bid].body_facing
            else:
                body["head_facing"] = hf_conf >= self.HEAD_FACING_THRESHOLD
                body["body_facing"] = bf_conf >= self.BODY_FACING_THRESHOLD

            body["head_facing_conf"] = round(hf_conf, 2)
            body["body_facing_conf"] = round(bf_conf, 2)

        gone = [bid for bid in self._states if bid not in seen_ids]
        for bid in gone:
            del self._states[bid]
