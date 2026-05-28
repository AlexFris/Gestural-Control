"""
Attention gesture detector — geometric open palm with gaze-gated dwell.

An open palm held toward the camera opens a "listening window" during which
gesture recognition (and training capture) is active.  No classifier is used;
palm-open is detected purely from landmark geometry.

The required dwell time shortens when gaze signals confirm the user is facing
the controlled device, giving faster activation when intent is unambiguous.

Each hand dict gets two new keys after detect() is called:
    hand["listening"]           : bool   — listening window is open
    hand["attention_dwell_pct"] : float  — 0.0–1.0 progress toward activation
                                           (0.0 when listening or idle)
"""

from __future__ import annotations

import time

from config import (
    ATTENTION_DWELL_NO_GAZE,
    ATTENTION_DWELL_BODY_GAZE,
    ATTENTION_DWELL_FULL_GAZE,
    ATTENTION_LISTEN_SECS,
    HAND_GRACE_FRAMES,
)

# (fingertip index, PIP joint index) for the four non-thumb fingers.
# Tip above PIP in screen-y (smaller y = higher on screen) → finger extended.
_FINGER_PAIRS = [
    (8,  6),   # index
    (12, 10),  # middle
    (16, 14),  # ring
    (20, 18),  # pinky
]


def _is_open_palm(lm_list: list) -> bool:
    """True when all four non-thumb fingers are extended (tip above PIP joint)."""
    if len(lm_list) < 21:
        return False
    for tip_i, pip_i in _FINGER_PAIRS:
        tip = lm_list[tip_i]
        pip = lm_list[pip_i]
        if len(tip) < 2 or len(pip) < 2:
            return False
        if tip[1] >= pip[1]:   # tip not above pip — finger curled
            return False
    return True


def _required_dwell(body: dict | None) -> int:
    """Frames of open-palm dwell required to open the listening window."""
    if body is None:
        return ATTENTION_DWELL_NO_GAZE
    hf = body.get("head_facing", False)
    bf = body.get("body_facing", False)
    if hf and bf:
        return ATTENTION_DWELL_FULL_GAZE
    if bf or hf:
        return ATTENTION_DWELL_BODY_GAZE
    return ATTENTION_DWELL_NO_GAZE


# ---------- Per-hand state ---------------------------------------------------

class _HandAttentionState:
    def __init__(self):
        self.listening      = False
        self._dwell_start: float | None = None  # monotonic time dwell began
        self._listen_expiry = 0.0               # monotonic time window closes

    def update(self, palm_open: bool, body: dict | None) -> tuple[bool, float]:
        """
        Returns (listening, dwell_pct).
        dwell_pct is 0.0–1.0 progress toward activation (0.0 when idle or already listening).
        """
        required = _required_dwell(body)
        now = time.monotonic()

        if self.listening:
            if palm_open:
                self._listen_expiry = now + ATTENTION_LISTEN_SECS  # refresh window
            elif now >= self._listen_expiry:
                self.listening    = False
                self._dwell_start = None
            return self.listening, 0.0

        # Not yet listening — accumulate dwell time
        if palm_open:
            if self._dwell_start is None:
                self._dwell_start = now
            elapsed = now - self._dwell_start
            if elapsed >= required:
                self.listening      = True
                self._listen_expiry = now + ATTENTION_LISTEN_SECS
                self._dwell_start   = None
                return True, 0.0
            return False, elapsed / required
        else:
            self._dwell_start = None
            return False, 0.0


# ---------- Public detector --------------------------------------------------

class AttentionDetector:
    """
    Call detect(hands, bodies) each frame.
    Writes hand["listening"] and hand["attention_dwell_pct"] into each hand dict.
    """

    def __init__(self):
        self._states: dict[int, _HandAttentionState] = {}
        self._frame_idx  = 0
        self._last_seen: dict[int, int] = {}

    def detect(self, hands: list[dict], bodies: list[dict]) -> None:
        self._frame_idx += 1
        body_by_id = {b["id"]: b for b in bodies if "id" in b}
        seen: set[int] = set()

        for hand in hands:
            hid  = hand.get("id")
            bid  = hand.get("body_id")
            body = body_by_id.get(bid) if bid is not None else None
            lm   = hand.get("lmList", [])

            palm_open = _is_open_palm(lm)

            if hid is not None:
                seen.add(hid)
                self._last_seen[hid] = self._frame_idx
                if hid not in self._states:
                    self._states[hid] = _HandAttentionState()
                listening, dwell_pct = self._states[hid].update(palm_open, body)
            else:
                # No stable ID — use raw signal with no hysteresis
                listening  = palm_open
                dwell_pct  = 0.0

            hand["listening"]           = listening
            hand["attention_dwell_pct"] = dwell_pct

        # Grace period: keep states alive for HAND_GRACE_FRAMES frames after last
        # detection so a brief dropout does not reset the listening window.
        # During absence no update() is called — the time-based expiry runs naturally.
        gone = [hid for hid in self._states
                if self._frame_idx - self._last_seen.get(hid, 0) > HAND_GRACE_FRAMES]
        for hid in gone:
            del self._states[hid]
            self._last_seen.pop(hid, None)

    def keep_alive(self, hand_id: int) -> None:
        """Extend the listening window for a hand that is still actively engaged.

        Call this after pointing / gesture detection for any listening hand that
        is still producing a recognised output, so the window does not expire
        mid-gesture.
        """
        state = self._states.get(hand_id)
        if state is not None and state.listening:
            state._listen_expiry = time.monotonic() + ATTENTION_LISTEN_SECS
