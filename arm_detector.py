"""
Per-body arm-raise detection from MediaPipe pose landmarks.

An arm is considered "raised" when:
  - the wrist is above the elbow in the image  (wrist.y < elbow.y)
  - the forearm vector (elbow→wrist) is within
    ARM_VERTICAL_TOLERANCE_DEG of vertical

Both conditions must be satisfied.  State is debounced with
ARM_FRAMES_NEEDED_UP / ARM_FRAMES_NEEDED_DOWN hysteresis per body.

Results written into each body dict:
    body["left_arm_raised"]   : bool
    body["right_arm_raised"]  : bool
"""

from __future__ import annotations
import math

from config import (
    ARM_VERTICAL_TOLERANCE_DEG,
    ARM_FRAMES_NEEDED_UP,
    ARM_FRAMES_NEEDED_DOWN,
)

_ELBOW_L = 13
_ELBOW_R = 14
_WRIST_L = 15
_WRIST_R = 16
_VIS     = 0.45


# ---------- Signal -----------------------------------------------------------

def _raised_signal(lm_list: list, elbow_idx: int, wrist_idx: int) -> bool:
    if elbow_idx >= len(lm_list) or wrist_idx >= len(lm_list):
        return False
    e, w = lm_list[elbow_idx], lm_list[wrist_idx]
    if len(e) < 4 or len(w) < 4:
        return False
    if e[3] < _VIS or w[3] < _VIS:
        return False

    dx = w[0] - e[0]
    dy = w[1] - e[1]   # positive = wrist lower in image

    if dy >= 0:         # wrist not above elbow
        return False

    # Angle between forearm vector and straight-up (0, -1).
    # atan2(|dx|, -dy): 0° = vertical, 90° = horizontal.
    angle = math.degrees(math.atan2(abs(dx), -dy))
    return angle <= ARM_VERTICAL_TOLERANCE_DEG


# ---------- Per-body hysteresis state ----------------------------------------

class _ArmState:
    def __init__(self):
        self.left_raised  = False
        self.right_raised = False
        self._l_on = 0;  self._l_off = 0
        self._r_on = 0;  self._r_off = 0

    def update(self, l_sig: bool, r_sig: bool):
        self.left_raised  = self._deb(self.left_raised,  l_sig, "_l")
        self.right_raised = self._deb(self.right_raised, r_sig, "_r")

    def _deb(self, current: bool, signal: bool, prefix: str) -> bool:
        on_attr  = prefix + "_on"
        off_attr = prefix + "_off"
        if signal:
            setattr(self, on_attr,  getattr(self, on_attr) + 1)
            setattr(self, off_attr, 0)
            if not current and getattr(self, on_attr) >= ARM_FRAMES_NEEDED_UP:
                return True
        else:
            setattr(self, off_attr, getattr(self, off_attr) + 1)
            setattr(self, on_attr,  0)
            if current and getattr(self, off_attr) >= ARM_FRAMES_NEEDED_DOWN:
                return False
        return current


# ---------- Public detector --------------------------------------------------

class ArmDetector:
    """Call detect(bodies) each frame.  Results written into each body dict."""

    def __init__(self):
        self._states: dict[int, _ArmState] = {}

    def detect(self, bodies: list[dict]) -> None:
        seen: set[int] = set()

        for body in bodies:
            bid = body.get("id")
            lm  = body.get("lmList", [])

            l_sig = _raised_signal(lm, _ELBOW_L, _WRIST_L)
            r_sig = _raised_signal(lm, _ELBOW_R, _WRIST_R)

            if bid is not None:
                seen.add(bid)
                if bid not in self._states:
                    self._states[bid] = _ArmState()
                self._states[bid].update(l_sig, r_sig)
                body["left_arm_raised"]  = self._states[bid].left_raised
                body["right_arm_raised"] = self._states[bid].right_raised
            else:
                body["left_arm_raised"]  = l_sig
                body["right_arm_raised"] = r_sig

        gone = [bid for bid in self._states if bid not in seen]
        for bid in gone:
            del self._states[bid]
