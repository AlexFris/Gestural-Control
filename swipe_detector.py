"""
Swipe gesture detector — rapid lateral wrist movement.

A swipe fires when the wrist travels horizontally fast enough and far enough
within a short rolling time window, and the motion is predominantly lateral.

Per-hand output key written by detect():
    hand["swipe"] : "left" | "right" | None

"left"  → undo
"right" → redo

When SWIPE_REQUIRE_LISTENING is True (default), swipes only fire while the
hand's listening window is open.  Dial gesture takes priority: if dial_active
is set on the hand, swipe detection is skipped for that hand.
"""

from __future__ import annotations
import math
import time
from collections import deque

from config import (
    SWIPE_WINDOW_SECS,
    SWIPE_MIN_DISPLACEMENT_PX,
    SWIPE_MIN_SPEED_PX_S,
    SWIPE_DIRECTION_RATIO,
    SWIPE_COOLDOWN_SECS,
    SWIPE_REQUIRE_LISTENING,
    HAND_GRACE_FRAMES,
)

_WRIST = 0
_MIN_SAMPLES = 3
_MIN_SPAN_SECS = 0.05   # need at least this much time in the window


class SwipeDetector:
    """
    Call detect(hands) each frame after attention and dial detection.
    Writes hand["swipe"] into each hand dict.
    """

    def __init__(self):
        self._history:   dict[int, deque]  = {}   # hid → deque of (t, x, y)
        self._cooldown:  dict[int, float]  = {}   # hid → monotonic expiry time
        self._last_seen: dict[int, int]    = {}
        self._frame_idx = 0

    def detect(self, hands: list[dict]) -> None:
        now = time.monotonic()
        self._frame_idx += 1

        for hand in hands:
            hand["swipe"] = None
            hid = hand.get("id")
            lm  = hand.get("lmList", [])

            if hid is None or len(lm) <= _WRIST:
                continue

            self._last_seen[hid] = self._frame_idx

            wx = float(lm[_WRIST][0])
            wy = float(lm[_WRIST][1])

            if hid not in self._history:
                self._history[hid] = deque()

            hist = self._history[hid]
            hist.append((now, wx, wy))

            # Trim entries outside the rolling window
            while hist and now - hist[0][0] > SWIPE_WINDOW_SECS:
                hist.popleft()

            # Mutual exclusion: dial takes priority
            if hand.get("dial_active", False):
                continue

            # Listening gate
            if SWIPE_REQUIRE_LISTENING and not hand.get("listening", False):
                continue

            # Cooldown — suppress re-fire
            if now < self._cooldown.get(hid, 0.0):
                continue

            if len(hist) < _MIN_SAMPLES:
                continue

            t0, x0, y0 = hist[0]
            t1, x1, y1 = hist[-1]
            dt = t1 - t0
            if dt < _MIN_SPAN_SECS:
                continue

            dx = x1 - x0
            dy = y1 - y0
            total = math.hypot(dx, dy)
            if total < 1.0:
                continue

            speed          = abs(dx) / dt
            directionality = abs(dx) / total

            if (abs(dx) >= SWIPE_MIN_DISPLACEMENT_PX
                    and speed >= SWIPE_MIN_SPEED_PX_S
                    and directionality >= SWIPE_DIRECTION_RATIO):
                hand["swipe"] = "right" if dx > 0 else "left"
                self._cooldown[hid] = now + SWIPE_COOLDOWN_SECS
                hist.clear()

        # Grace-period cleanup — remove state for hands gone too long
        gone = [hid for hid in self._last_seen
                if self._frame_idx - self._last_seen.get(hid, 0) > HAND_GRACE_FRAMES]
        for hid in gone:
            self._history.pop(hid, None)
            self._cooldown.pop(hid, None)
            self._last_seen.pop(hid, None)
