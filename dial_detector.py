"""
Rotary dial gesture detector.

Activation — claw pose:
    All four fingers (index through pinky) must be in a moderate curl
    (neither extended like an open palm, nor tightly closed like a fist).
    The thumb-to-pinky span must be wide enough to rule out a fist.
    Requires DIAL_ENTRY_FRAMES consecutive valid frames before going active.

Rotation:
    Measured as the angle of the thumb-tip → pinky-tip vector.
    Delta is phase-unwrapped each frame (shortest angular path, handles ±180°
    wrap) and EMA-smoothed.  A dead zone suppresses jitter when holding still.

Speed scaling:
    output_delta = raw_delta × max(1, |raw_delta| / DIAL_BASE_SPEED_DEG)
    Slow, deliberate turns produce fine-grained output; fast flicks are
    amplified non-linearly for coarse/quick changes.

Exit conditions:
    1. Claw pose is no longer detected (hand opens or closes fully).
    2. Wrist centroid jumps more than DIAL_TRANSLATION_EXIT_PX in one frame —
       user is repositioning their arm after finishing the interaction.

Per-hand output keys written by detect():
    hand["dial_active"]      : bool  — dial is grabbed and rotating
    hand["dial_delta"]       : float — scaled rotation this frame (degrees, signed)
    hand["dial_angle"]       : float — current smoothed thumb-pinky angle (degrees)
    hand["dial_accumulated"] : float — total rotation since grab start (degrees)
"""

from __future__ import annotations
import math
import time

from config import (
    DIAL_HAND_SIZE_MIN,
    DIAL_THUMB_PINKY_MIN_RATIO,
    DIAL_FINGER_REACH_MIN,
    DIAL_FINGER_REACH_MAX,
    DIAL_ANGLE_SMOOTH_TAU,
    DIAL_DEADZONE_DEG,
    DIAL_BASE_SPEED_DEG,
    DIAL_TRANSLATION_EXIT_PX,
    DIAL_ENTRY_FRAMES,
    DIAL_EXIT_GRACE_FRAMES,
    DIAL_RESUME_SECS,
    CONTROL_CONFIDENCE_THRESHOLD,
    HAND_GRACE_FRAMES,
)

# Landmark indices
_WRIST      =  0
_THUMB_TIP  =  4
_INDEX_TIP  =  8
_MIDDLE_MCP =  9
_MIDDLE_TIP = 12
_RING_TIP   = 16
_PINKY_TIP  = 20


def _hand_size(lm: list) -> float:
    """Wrist-to-middle-MCP distance as hand size proxy."""
    return math.hypot(lm[_MIDDLE_MCP][0] - lm[_WRIST][0],
                      lm[_MIDDLE_MCP][1] - lm[_WRIST][1])


def _is_claw(lm: list) -> bool:
    """Return True when the hand is in a claw pose.

    Checks three conditions:
    1. Thumb-pinky span wide enough to exclude a fist (finger collapse).
    2. No finger is extended (excludes open palm and pointing).
    3. Middle/ring/pinky are not too tightly curled (excludes fist).
    """
    if len(lm) < 21:
        return False

    hs = _hand_size(lm)
    if hs < DIAL_HAND_SIZE_MIN:
        return False

    # Condition 1: thumb-pinky spread
    tp = math.hypot(lm[_THUMB_TIP][0] - lm[_PINKY_TIP][0],
                    lm[_THUMB_TIP][1] - lm[_PINKY_TIP][1])
    if tp / hs < DIAL_THUMB_PINKY_MIN_RATIO:
        return False

    wx, wy = lm[_WRIST][0], lm[_WRIST][1]

    # Condition 2: no finger extended
    for tip_i in (_INDEX_TIP, _MIDDLE_TIP, _RING_TIP, _PINKY_TIP):
        reach = math.hypot(lm[tip_i][0] - wx, lm[tip_i][1] - wy)
        if reach / hs >= DIAL_FINGER_REACH_MAX:
            return False

    # Condition 3: middle/ring/pinky not tightly fisted
    for tip_i in (_MIDDLE_TIP, _RING_TIP, _PINKY_TIP):
        reach = math.hypot(lm[tip_i][0] - wx, lm[tip_i][1] - wy)
        if reach / hs < DIAL_FINGER_REACH_MIN:
            return False

    return True


def _thumb_pinky_angle(lm: list) -> float:
    """Angle in degrees of the vector from thumb tip to pinky tip."""
    dx = lm[_PINKY_TIP][0] - lm[_THUMB_TIP][0]
    dy = lm[_PINKY_TIP][1] - lm[_THUMB_TIP][1]
    return math.degrees(math.atan2(dy, dx))


def _angular_delta(a: float, b: float) -> float:
    """Shortest signed angular difference b − a, degrees, result in (−180, 180]."""
    return (b - a + 180.0) % 360.0 - 180.0


class DialDetector:
    """
    Call detect(hands) each frame after hand tracking.
    Writes dial state keys into each hand dict (see module docstring).
    """

    def __init__(self):
        self._frame_idx  = 0
        self._last_seen:    dict[int, int]               = {}
        self._entry_count:  dict[int, int]               = {}
        self._exit_grace:   dict[int, int]               = {}  # frames since last valid claw
        self._active:       dict[int, bool]              = {}
        self._angle_smooth: dict[int, float]             = {}
        self._prev_angle:   dict[int, float]             = {}
        self._wrist_prev:   dict[int, tuple[float, float]] = {}
        self._accumulated:  dict[int, float]             = {}
        # Stores state on genuine exit so a quick re-activation can resume
        # rather than starting from zero.
        self._resume_data:  dict[int, dict]              = {}
        self._last_time = 0.0

    def detect(self, hands: list[dict]) -> None:
        self._frame_idx += 1
        now = time.monotonic()
        dt  = now - self._last_time if self._last_time > 0.0 else 1 / 30.0
        self._last_time = now
        alpha = max(0.05, min(0.95, 1.0 - math.exp(-dt / DIAL_ANGLE_SMOOTH_TAU)))

        seen: set[int] = set()

        for hand in hands:
            hid = hand.get("id")
            lm  = hand.get("lmList", [])

            if hid is not None:
                seen.add(hid)
                self._last_seen[hid] = self._frame_idx

            # Primary: use gesture classifier if it has run (model loaded).
            # "gesture" key is only present on the hand dict when the classifier
            # has been called this frame.  When no model is loaded, fall back to
            # the geometric _is_claw() check.
            if "gesture" in hand:
                claw = (hand["gesture"] == "dial"
                        and hand.get("gesture_conf", 0.0) >= CONTROL_CONFIDENCE_THRESHOLD)
            else:
                claw = _is_claw(lm)

            # ---- Translation exit check ------------------------------------
            wrist_pos = (float(lm[_WRIST][0]), float(lm[_WRIST][1])) \
                        if len(lm) > _WRIST else None
            translation_exit = False
            if wrist_pos is not None and hid is not None and hid in self._wrist_prev:
                wp = self._wrist_prev[hid]
                if math.hypot(wrist_pos[0] - wp[0], wrist_pos[1] - wp[1]) \
                        > DIAL_TRANSLATION_EXIT_PX:
                    translation_exit = True
            if wrist_pos is not None and hid is not None:
                self._wrist_prev[hid] = wrist_pos

            # ---- Entry / exit state machine --------------------------------
            if hid is not None:
                if claw and not translation_exit:
                    self._entry_count[hid] = self._entry_count.get(hid, 0) + 1
                    self._exit_grace[hid]  = 0
                else:
                    self._entry_count[hid] = 0
                    # Instant exit on translation; otherwise count dropout frames
                    self._exit_grace[hid]  = DIAL_EXIT_GRACE_FRAMES \
                                             if translation_exit \
                                             else self._exit_grace.get(hid, 0) + 1

                grace_expired = self._exit_grace.get(hid, 0) >= DIAL_EXIT_GRACE_FRAMES

                if self._active.get(hid, False):
                    if grace_expired:
                        # Genuine exit — snapshot state so a quick re-activation
                        # can resume rather than starting from zero.
                        self._resume_data[hid] = {
                            "accumulated":   self._accumulated.get(hid, 0.0),
                            "angle_smooth":  self._angle_smooth.get(hid),
                            "prev_angle":    self._prev_angle.get(hid),
                            "exit_time":     now,
                        }
                        self._active[hid] = False
                        self._angle_smooth.pop(hid, None)
                        self._prev_angle.pop(hid, None)
                        self._accumulated[hid] = 0.0
                else:
                    if self._entry_count.get(hid, 0) >= DIAL_ENTRY_FRAMES:
                        self._active[hid]     = True
                        self._exit_grace[hid] = 0
                        # Resume from last session if it ended recently enough
                        resume = self._resume_data.pop(hid, None)
                        if (resume is not None
                                and DIAL_RESUME_SECS > 0
                                and now - resume["exit_time"] <= DIAL_RESUME_SECS):
                            self._accumulated[hid] = resume["accumulated"]
                            if resume["angle_smooth"] is not None:
                                self._angle_smooth[hid] = resume["angle_smooth"]
                            if resume["prev_angle"] is not None:
                                self._prev_angle[hid] = resume["prev_angle"]

            active = self._active.get(hid, False) if hid is not None else False

            # ---- Angle + delta computation ---------------------------------
            # Only update angle on frames where the claw pose is actually valid.
            # During the exit-grace window (active but briefly not detecting claw)
            # we report delta=0 and preserve the last known angle and accumulated value.
            dial_delta       = 0.0
            dial_angle       = self._angle_smooth.get(hid, 0.0) \
                               if hid is not None else 0.0
            dial_accumulated = self._accumulated.get(hid, 0.0) \
                               if hid is not None else 0.0

            if active and claw and len(lm) >= 21:
                raw_angle = _thumb_pinky_angle(lm)

                # EMA-smooth the angle using angular delta to handle ±180° wrap
                if hid is not None:
                    if hid in self._angle_smooth:
                        prev_s = self._angle_smooth[hid]
                        smoothed = prev_s + _angular_delta(prev_s, raw_angle) * alpha
                        self._angle_smooth[hid] = smoothed
                    else:
                        self._angle_smooth[hid] = raw_angle
                dial_angle = self._angle_smooth.get(hid, raw_angle) \
                             if hid is not None else raw_angle

                # Delta from previous frame
                if hid is not None and hid in self._prev_angle:
                    raw_delta = _angular_delta(self._prev_angle[hid], dial_angle)

                    # Dead zone — suppress jitter when holding still
                    if abs(raw_delta) < DIAL_DEADZONE_DEG:
                        raw_delta = 0.0

                    # Speed scaling: quadratic above base speed
                    scale = max(1.0, abs(raw_delta) / DIAL_BASE_SPEED_DEG)
                    dial_delta = raw_delta * scale

                    self._accumulated[hid] = \
                        self._accumulated.get(hid, 0.0) + dial_delta
                    dial_accumulated = self._accumulated[hid]

                if hid is not None:
                    self._prev_angle[hid] = dial_angle

            hand["dial_active"]      = active
            hand["dial_delta"]       = dial_delta
            hand["dial_angle"]       = dial_angle
            hand["dial_accumulated"] = dial_accumulated

        # ---- Grace period cleanup ------------------------------------------
        gone = [hid for hid in self._last_seen
                if self._frame_idx - self._last_seen.get(hid, 0) > HAND_GRACE_FRAMES]
        for hid in gone:
            self._entry_count.pop(hid, None)
            self._exit_grace.pop(hid, None)
            self._active.pop(hid, None)
            self._angle_smooth.pop(hid, None)
            self._prev_angle.pop(hid, None)
            self._wrist_prev.pop(hid, None)
            self._accumulated.pop(hid, None)
            self._resume_data.pop(hid, None)
            self._last_seen.pop(hid, None)
