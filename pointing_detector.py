"""
Pointing gesture detector — geometric index-finger point with zone dwell-click.

Detection:
    Index fingertip (8) must be above PIP (6) in screen-y (extended).
    Middle (12), ring (16), and pinky (20) tips must be BELOW their PIP joints (curled).
    Thumb state is ignored.

Activation:
    If POINT_DIRECT_IF_HEAD_FACING is True and the associated body has head_facing,
    pointing fires without the open-palm attention gesture.  Otherwise the hand
    must already be in its listening window.

Zone modes:
    "moment" — fires once on dwell completion, then resets (one-shot commands)
    "toggle" — first dwell turns ON; cursor must leave before another dwell turns OFF
    "hold"   — active while cursor stays inside after dwell; releases on cursor exit

Per-hand output keys written by detect():
    hand["pointing"]           : bool       — pointing gesture is active
    hand["point_pos"]          : (x, y)     — index fingertip pixel coords (when pointing)
    hand["point_zone"]         : str | None — label of zone under cursor, or None
    hand["point_dwell_pct"]    : float      — 0.0–1.0 dwell progress (1.0 = locked post-fire)
    hand["point_fired"]        : bool       — True for exactly one frame when dwell completes
    hand["point_zone_mode"]    : str | None — mode of the current zone
    hand["point_hold_release"] : str | None — zone label if a hold zone just released
"""

from __future__ import annotations

import math
import time

from config import (
    CAMERA_WIDTH, CAMERA_HEIGHT,
    POINT_DIRECT_IF_HEAD_FACING,
    POINT_DWELL_SECS,
    POINT_ZONES,
    POINT_BODY_RELATIVE,
    POINT_BODY_RANGE_H,
    POINT_BODY_RANGE_V,
    POINT_CURSOR_SMOOTH_TAU,
    POINT_CURSOR_DEADZONE_PX,
    POINT_CURSOR_HOME,
    POINT_CURSOR_RESET_SECS,
    POINT_ZONE_EXIT_GRACE_SECS,
    HAND_GRACE_FRAMES,
)

# Landmark indices
_WRIST                   =  0
_INDEX_MCP, _INDEX_PIP, _INDEX_TIP = 5, 6, 8
_MIDDLE_MCP                        = 9
_MIDDLE_TIP, _MIDDLE_PIP = 12, 10
_RING_TIP,   _RING_PIP   = 16, 14
_PINKY_TIP,  _PINKY_PIP  = 20, 18

# Build a label → mode lookup from the zone definitions
_ZONE_MODES: dict[str, str] = {z[0]: z[1] for z in POINT_ZONES}

# Pose landmark indices needed for body-relative mapping
_SHOULDER_L = 11
_SHOULDER_R = 12
_MIN_SHOULDER_VIS   = 0.3   # below this the shoulder is unreliable
_MIN_SHOULDER_WIDTH = 20    # px — degenerate if user is sideways or very far


def _body_relative_coords(raw_px: int, raw_py: int,
                          body: dict | None) -> tuple[float, float] | None:
    """Return the normalised arm direction (rel_x, rel_y) relative to the body.

    Both values are in units of shoulder-width: 0.0 means the fingertip is
    directly above the shoulder midpoint, ±1.0 means one shoulder-width to
    the side / above-below.

    Returns None when body data is missing or degenerate so the caller can
    fall back gracefully.
    """
    if not POINT_BODY_RELATIVE or body is None:
        return None

    lms = body.get("lmList", [])
    if len(lms) <= _SHOULDER_R:
        return None

    ls = lms[_SHOULDER_L]
    rs = lms[_SHOULDER_R]
    if ls[3] < _MIN_SHOULDER_VIS or rs[3] < _MIN_SHOULDER_VIS:
        return None

    shoulder_width = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
    if shoulder_width < _MIN_SHOULDER_WIDTH:
        return None

    mid_x = (ls[0] + rs[0]) / 2.0
    mid_y = (ls[1] + rs[1]) / 2.0
    return ((raw_px - mid_x) / shoulder_width,
            (raw_py - mid_y) / shoulder_width)


def _is_pointing(lm_list: list) -> bool:
    """Index extended, middle+ring+pinky curled.

    Two-stage check:
    1. Y-axis: index tip above its PIP; middle/ring/pinky tips below their PIPs.
    2. Extension ratio: wrist-to-index-tip distance must be ≥1.4× the wrist-to-
       middle-MCP distance (hand size proxy).  This rejects a thumbs-up where the
       index is partially uncurled but not truly extended.
    """
    if len(lm_list) < 21:
        return False
    # Index extended in y
    if lm_list[_INDEX_TIP][1] >= lm_list[_INDEX_PIP][1]:
        return False
    # Other fingers curled
    for tip_i, pip_i in ((_MIDDLE_TIP, _MIDDLE_PIP),
                         (_RING_TIP,   _RING_PIP),
                         (_PINKY_TIP,  _PINKY_PIP)):
        if lm_list[tip_i][1] < lm_list[pip_i][1]:
            return False
    # Extension ratio: index tip must be meaningfully far from wrist
    wx, wy = lm_list[_WRIST][0], lm_list[_WRIST][1]
    hand_size = math.hypot(lm_list[_MIDDLE_MCP][0] - wx,
                           lm_list[_MIDDLE_MCP][1] - wy)
    if hand_size < 1:
        return False
    reach = math.hypot(lm_list[_INDEX_TIP][0] - wx,
                       lm_list[_INDEX_TIP][1] - wy)
    return reach / hand_size >= 1.4


def _zone_for(px: int, py: int) -> str | None:
    """Return the label of the zone containing (px, py), or None."""
    for label, _mode, zx, zy, zw, zh in POINT_ZONES:
        if zx <= px <= zx + zw and zy <= py <= zy + zh:
            return label
    return None


# ---------- Per-hand dwell state ---------------------------------------------

class _PointState:
    """Tracks dwell progress for one hand.

    After a "toggle" or "hold" zone fires, the state is *locked*: dwell shows
    as 100% but no re-fire happens until the cursor leaves the zone.

    "moment" zones reset immediately after fire.

    Zone exit has a short grace period (POINT_ZONE_EXIT_GRACE_SECS): if the
    cursor briefly leaves a zone due to jitter and returns, the dwell timer is
    preserved.  Only a sustained exit (≥ the grace duration) resets the dwell.
    """

    def __init__(self):
        self._current_zone: str | None   = None
        self._dwell_start:  float | None = None
        self._locked:       bool         = False
        self._exit_since:   float | None = None  # when cursor first left current zone

    def update(self, pointing: bool, px: int, py: int) -> tuple[str | None, float, bool]:
        """Returns (zone_label, dwell_pct, fired)."""
        if not pointing:
            self._current_zone = None
            self._dwell_start  = None
            self._locked       = False
            self._exit_since   = None
            return None, 0.0, False

        zone = _zone_for(px, py)

        if zone == self._current_zone:
            # Cursor back in (or still in) the active zone — cancel any exit timer
            self._exit_since = None
        elif zone is not None:
            # Entered a different zone — switch immediately (no grace for new zone entry)
            self._locked       = False
            self._current_zone = zone
            self._dwell_start  = time.monotonic()
            self._exit_since   = None
        else:
            # Cursor is outside all zones
            if self._current_zone is not None:
                if self._exit_since is None:
                    self._exit_since = time.monotonic()
                elif time.monotonic() - self._exit_since >= POINT_ZONE_EXIT_GRACE_SECS:
                    # Sustained exit — genuinely left the zone
                    self._locked       = False
                    self._current_zone = None
                    self._dwell_start  = None
                    self._exit_since   = None
                # else: still within grace — keep current zone alive

        if self._current_zone is None:
            return None, 0.0, False

        if self._locked:
            return self._current_zone, 1.0, False

        elapsed = time.monotonic() - self._dwell_start
        pct     = min(elapsed / POINT_DWELL_SECS, 1.0)

        if elapsed < POINT_DWELL_SECS:
            return self._current_zone, pct, False

        # Dwell complete — fire
        zone_fired = self._current_zone
        mode = _ZONE_MODES.get(zone_fired, "moment")
        if mode == "moment":
            self._current_zone = None
            self._dwell_start  = None
        else:
            self._locked = True

        return zone_fired, 1.0, True


# ---------- Public detector --------------------------------------------------

class PointingDetector:
    """
    Call detect(hands, bodies) each frame after AttentionDetector and GazeDetector.
    Writes pointing state keys into each hand dict (see module docstring).

    Toggle zone states are accessible via the zone_states property and should be
    passed to the overlay each frame.
    """

    def __init__(self):
        self._states:         dict[int, _PointState]        = {}
        self._frame_idx  = 0
        self._last_seen:      dict[int, int]                = {}
        self._toggle_active:  dict[str, bool]               = {}
        self._hold_active:    dict[int, str | None]         = {}
        self._rel_smooth:         dict[int, tuple[float, float]] = {}  # EMA on normalised arm direction
        self._cursor_smooth:      dict[int, tuple[float, float]] = {}  # EMA on pixel cursor position
        self._cursor_ref:         dict[int, tuple[float, float]] = {}  # arm direction at activation
        self._point_absent_since: dict[int, float]               = {}  # time pointing last went False
        self._last_time = 0.0

    @property
    def zone_states(self) -> dict[str, bool]:
        """Returns {zone_label: is_on} for all toggle zones."""
        return {z[0]: self._toggle_active.get(z[0], False)
                for z in POINT_ZONES if z[1] == "toggle"}

    def detect(self, hands: list[dict], bodies: list[dict]) -> None:
        self._frame_idx += 1
        now  = time.monotonic()
        dt   = now - self._last_time if self._last_time > 0.0 else 1 / 30.0
        self._last_time = now
        alpha = max(0.05, min(0.95, 1.0 - math.exp(-dt / POINT_CURSOR_SMOOTH_TAU)))

        body_by_id = {b["id"]: b for b in bodies if "id" in b}
        seen: set[int] = set()

        for hand in hands:
            hid = hand.get("id")
            bid = hand.get("body_id")
            lm  = hand.get("lmList", [])

            if hid is not None:
                seen.add(hid)
                self._last_seen[hid] = self._frame_idx
                if hid not in self._states:
                    self._states[hid] = _PointState()
                state = self._states[hid]
            else:
                state = _PointState()

            # Geometric pointing check
            geom_ok = _is_pointing(lm)

            # Mutual exclusion: dial takes priority over pointing for the same hand
            if hand.get("dial_active", False):
                geom_ok = False

            # Activation: head_facing bypasses listening window if configured
            activated = False
            if geom_ok:
                if POINT_DIRECT_IF_HEAD_FACING:
                    body = body_by_id.get(bid) if bid is not None else None
                    if body is not None and body.get("head_facing", False):
                        activated = True
                if not activated:
                    activated = hand.get("listening", False)

            pointing = geom_ok and activated

            if pointing and len(lm) > _INDEX_TIP:
                raw_px, raw_py = lm[_INDEX_TIP][0], lm[_INDEX_TIP][1]
                body = body_by_id.get(bid) if bid is not None else None
                coords = _body_relative_coords(raw_px, raw_py, body)

                if coords is not None:
                    rel_x, rel_y = coords
                    # Smooth the normalised arm direction before pixel mapping so
                    # shoulder and fingertip landmark jitter is removed at source.
                    if hid is not None:
                        if hid in self._rel_smooth:
                            rx, ry = self._rel_smooth[hid]
                            rx = rx * (1.0 - alpha) + rel_x * alpha
                            ry = ry * (1.0 - alpha) + rel_y * alpha
                            self._rel_smooth[hid] = (rx, ry)
                            rel_x, rel_y = rx, ry
                        else:
                            self._rel_smooth[hid] = (rel_x, rel_y)
                    # First pointing frame: record smoothed arm direction as reference.
                    if hid is not None and hid not in self._cursor_ref:
                        self._cursor_ref[hid] = (rel_x, rel_y)
                    ref = self._cursor_ref.get(hid, (rel_x, rel_y)) if hid is not None \
                          else (rel_x, rel_y)
                    dx = rel_x - ref[0]
                    dy = rel_y - ref[1]
                    mapped_x = round(CAMERA_WIDTH  * (POINT_CURSOR_HOME[0] + dx / POINT_BODY_RANGE_H))
                    mapped_y = round(CAMERA_HEIGHT * (POINT_CURSOR_HOME[1] + dy / POINT_BODY_RANGE_V))
                    mapped_x = max(0, min(CAMERA_WIDTH  - 1, mapped_x))
                    mapped_y = max(0, min(CAMERA_HEIGHT - 1, mapped_y))
                else:
                    # No body data — fall back to raw fingertip
                    mapped_x, mapped_y = raw_px, raw_py

                # EMA smoothing with motion-scaled dead zone.
                # alpha is multiplied by how far the cursor moved relative to the
                # dead zone radius: within the radius alpha→0 (stationary = frozen),
                # beyond it alpha is unmodified (intentional movement = full speed).
                if hid is not None and hid in self._cursor_smooth:
                    sx, sy = self._cursor_smooth[hid]
                    dist = math.hypot(mapped_x - sx, mapped_y - sy)
                    eff_alpha = alpha * min(dist / POINT_CURSOR_DEADZONE_PX, 1.0)
                    sx = sx * (1.0 - eff_alpha) + mapped_x * eff_alpha
                    sy = sy * (1.0 - eff_alpha) + mapped_y * eff_alpha
                    self._cursor_smooth[hid] = (sx, sy)
                    px, py = round(sx), round(sy)
                else:
                    # First frame: cursor is already at home (delta = 0 → mapped = home)
                    if hid is not None:
                        self._cursor_smooth[hid] = (float(mapped_x), float(mapped_y))
                    px, py = mapped_x, mapped_y

                # Pointing is active — clear any pending absence timer
                if hid is not None:
                    self._point_absent_since.pop(hid, None)
            else:
                # Not pointing — only reset smooth/ref after sustained absence.
                # Brief finger-curl frames (< POINT_CURSOR_RESET_SECS) preserve
                # the cursor position so a momentary dropout doesn't snap to home.
                if hid is not None:
                    if hid not in self._point_absent_since:
                        self._point_absent_since[hid] = now
                    elif now - self._point_absent_since[hid] >= POINT_CURSOR_RESET_SECS:
                        self._cursor_smooth.pop(hid, None)
                        self._cursor_ref.pop(hid, None)
                        self._rel_smooth.pop(hid, None)
                        self._point_absent_since.pop(hid, None)
                px, py = 0, 0

            # Note previous held zone before updating state
            prev_held = self._hold_active.get(hid) if hid is not None else None

            zone, dwell_pct, fired = state.update(pointing, px, py)
            mode = _ZONE_MODES.get(zone, "moment") if zone else None

            # ---------- Hold release detection --------------------------------
            hold_release = None
            if prev_held is not None:
                if zone != prev_held or not pointing:
                    hold_release = prev_held
                    if hid is not None:
                        self._hold_active[hid] = None

            # ---------- Fire processing by mode -------------------------------
            if fired and zone is not None:
                if mode == "toggle":
                    self._toggle_active[zone] = not self._toggle_active.get(zone, False)
                elif mode == "hold":
                    if hid is not None:
                        self._hold_active[hid] = zone

            held = self._hold_active.get(hid) if hid is not None else None

            hand["pointing"]           = pointing
            hand["point_pos"]          = (px, py) if pointing else None
            hand["point_zone"]         = zone
            hand["point_dwell_pct"]    = dwell_pct
            hand["point_fired"]        = fired
            hand["point_zone_mode"]    = mode
            hand["point_held_zone"]    = held
            hand["point_hold_release"] = hold_release

        # Grace period: preserve dwell state for HAND_GRACE_FRAMES after last detection
        gone = [hid for hid in self._states
                if self._frame_idx - self._last_seen.get(hid, 0) > HAND_GRACE_FRAMES]
        for hid in gone:
            if self._hold_active.get(hid):
                self._hold_active[hid] = None
            del self._states[hid]
            self._last_seen.pop(hid, None)
            self._cursor_smooth.pop(hid, None)
            self._cursor_ref.pop(hid, None)
            self._rel_smooth.pop(hid, None)
            self._point_absent_since.pop(hid, None)
