"""
All OpenCV drawing for the main window.

Default view (always on):
    - Hand landmarks + connections
    - Hand label near each hand: "B0-L" / "B0-R" (or "?-L" if unassigned)
    - Body ID near each body's shoulder
    - FPS + camera source

Debug view (toggle with D):
    - Body upper-arm skeleton
    - Body bounding box
    - Hand bounding box

Instructions strip (toggle with I):
    - Key bindings shown at bottom of frame

All sizes and positions are defined for a 1280-wide frame and scaled
automatically so the overlay remains legible at any window resolution.
"""

from __future__ import annotations
import math
import time
import cv2
import numpy as np

from config import POINT_ZONES, POINT_CURSOR_RADIUS, SWIPE_FLASH_SECS

C_BODY_BOX    = (0,   200,   0)
C_BODY_LABEL  = (0,   220, 220)
C_HAND_BOX    = (255,   0, 255)
C_HAND_LABEL  = (220, 220,   0)
C_UNASSIGNED  = (0,  140, 255)
C_LM_LINE     = (120, 120, 255)
C_LM_TIP      = (0,   255,   0)
C_LM_KNUCKLE  = (255, 200,   0)
C_LM_DOT      = (220, 220, 220)
C_FPS         = (0,   255,   0)
C_INFO        = (160, 160, 160)
C_TRAIN       = (0,    80, 255)
C_RECORD_IDLE = (0,   165, 255)   # orange  — training mode, not actively recording
C_RECORD_LIVE = (0,    0,  220)   # red     — continuous recording in progress
C_GAZE_ON     = (0,   255, 120)   # bright green — state active
C_GAZE_OFF    = (80,   80,  80)   # dark grey — state inactive
C_LISTEN_RING = (0,   255, 120)   # bright green — listening window open
C_DWELL_ARC   = (0,   200, 200)   # yellow-cyan  — dwell building up
C_ZONE_IDLE   = (60,   60,  60)   # dark grey — idle
C_ZONE_HOVER  = (200, 200,   0)   # yellow — cursor hovering, dwell building
C_ZONE_ON     = (0,   210,  80)   # green — toggle ON
C_ZONE_HELD   = (0,   140, 255)   # orange-blue — hold active
C_ZONE_FIRE   = (0,   255, 200)   # bright cyan — just fired
C_CURSOR      = (255, 255, 255)   # white — pointing cursor crosshair
C_CURSOR_DWELL= (0,   200, 255)   # dwell arc around cursor
C_DIAL        = (0,   210, 255)   # yellow-cyan — dial active
C_SWIPE       = (0,   200, 255)   # amber-cyan  — swipe flash

_MODE_BADGE   = {"toggle": "T", "hold": "H", "moment": "M"}

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_PLAIN = cv2.FONT_HERSHEY_PLAIN

_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

_POSE_UPPER_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
]

_POSE_FACE_CONNECTIONS = [(0,7),(0,8),(2,5)]
_POSE_FACE_DOT_LMS     = {0, 2, 5, 7, 8}
_VIS_FACE_DRAW         = 0.10

_FINGERTIPS = {4, 8, 12, 16, 20}
_KNUCKLES   = {5, 9, 13, 17}

_SHOULDER_L   = 11
_POSE_DOT_LMS = {11, 12, 13, 14, 23, 24}


def _t(n: float, s: float) -> int:
    """Scale n by s and round; minimum 1 (for line widths / circle radii)."""
    return max(1, round(n * s))


def _draw_hand_landmarks(img: np.ndarray, lm_list: list, s: float):
    lw = _t(2, s)
    r  = _t(5, s)
    for a, b in _HAND_CONNECTIONS:
        if a < len(lm_list) and b < len(lm_list):
            cv2.line(img, (lm_list[a][0], lm_list[a][1]),
                          (lm_list[b][0], lm_list[b][1]), C_LM_LINE, lw)
    for i, lm in enumerate(lm_list):
        colour = C_LM_TIP if i in _FINGERTIPS else \
                 C_LM_KNUCKLE if i in _KNUCKLES else C_LM_DOT
        cv2.circle(img, (lm[0], lm[1]), r, colour, cv2.FILLED)


def _draw_pose_skeleton(img: np.ndarray, lm_list: list, s: float):
    lw_body = _t(2, s)
    r_body  = _t(4, s)
    lw_face = _t(1, s)
    r_face  = _t(3, s)

    for a, b in _POSE_UPPER_CONNECTIONS:
        if a >= len(lm_list) or b >= len(lm_list):
            continue
        pa, pb = lm_list[a], lm_list[b]
        if pa[3] < 0.5 or pb[3] < 0.5:
            continue
        cv2.line(img, (pa[0], pa[1]), (pb[0], pb[1]), C_BODY_BOX, lw_body)
    for i, lm in enumerate(lm_list):
        if i in _POSE_DOT_LMS and lm[3] >= 0.5:
            cv2.circle(img, (lm[0], lm[1]), r_body, C_BODY_BOX, cv2.FILLED)

    for a, b in _POSE_FACE_CONNECTIONS:
        if a >= len(lm_list) or b >= len(lm_list):
            continue
        pa, pb = lm_list[a], lm_list[b]
        if pa[3] < _VIS_FACE_DRAW or pb[3] < _VIS_FACE_DRAW:
            continue
        cv2.line(img, (pa[0], pa[1]), (pb[0], pb[1]), C_BODY_LABEL, lw_face)
    for i, lm in enumerate(lm_list):
        if i in _POSE_FACE_DOT_LMS and lm[3] >= _VIS_FACE_DRAW:
            cv2.circle(img, (lm[0], lm[1]), r_face, C_BODY_LABEL, cv2.FILLED)


def _draw_pointing_zones(
    img: np.ndarray,
    hands: list[dict],
    sx: float, sy: float,
    s: float,
    zone_states: dict[str, bool],
):
    """Render fixed click zones and the pointing cursor with dwell arc."""
    hover_zones: set[str]          = set()
    fired_zones: set[str]          = set()
    held_zones:  set[str]          = set()
    dwell_by_zone: dict[str, float] = {}

    for hand in hands:
        pz = hand.get("point_zone")
        if pz:
            if hand.get("pointing"):
                hover_zones.add(pz)
            dwell_by_zone[pz] = max(dwell_by_zone.get(pz, 0.0),
                                    hand.get("point_dwell_pct", 0.0))
        if hand.get("point_fired") and pz:
            fired_zones.add(pz)
        if hand.get("point_held_zone"):
            held_zones.add(hand["point_held_zone"])

    thick_idle  = _t(1, s)
    thick_act   = _t(2, s)
    fscale_lbl  = 0.55 * s
    fscale_badge= 0.40 * s

    for label, mode, zx, zy, zw, zh in POINT_ZONES:
        x0 = round(zx * sx);  y0 = round(zy * sy)
        x1 = round((zx + zw) * sx);  y1 = round((zy + zh) * sy)
        cx = (x0 + x1) // 2;  cy = (y0 + y1) // 2

        # Priority: fired > held > toggle-on > hover > idle
        if label in fired_zones:
            color = C_ZONE_FIRE;  thick = thick_act
        elif label in held_zones:
            color = C_ZONE_HELD;  thick = thick_act
        elif zone_states.get(label, False):
            color = C_ZONE_ON;    thick = thick_act
        elif label in hover_zones:
            color = C_ZONE_HOVER; thick = thick_act
        else:
            color = C_ZONE_IDLE;  thick = thick_idle

        cv2.rectangle(img, (x0, y0), (x1, y1), color, thick)

        # Label centred in zone
        cv2.putText(img, label, (cx - round(20 * s), cy + round(6 * s)),
                    FONT, fscale_lbl, color, thick_idle)

        # Mode badge — small letter in top-right corner of zone
        badge = _MODE_BADGE.get(mode, "")
        if badge:
            bw, _ = cv2.getTextSize(badge, FONT, fscale_badge, 1)[0]
            cv2.putText(img, badge,
                        (x1 - bw - round(4 * s), y0 + round(12 * s)),
                        FONT, fscale_badge, color, 1)

    # Cursor per pointing hand
    r_cursor = round(POINT_CURSOR_RADIUS * s)
    lw_cursor = _t(2, s)
    cross_len = round(10 * s)

    for hand in hands:
        if not hand.get("pointing"):
            continue
        pos = hand.get("point_pos")
        if not pos:
            continue
        # pos is in camera-resolution space; scale to display
        px = round(pos[0] * sx)
        py = round(pos[1] * sy)

        # Crosshair
        cv2.line(img, (px - cross_len, py), (px + cross_len, py), C_CURSOR, lw_cursor)
        cv2.line(img, (px, py - cross_len), (px, py + cross_len), C_CURSOR, lw_cursor)
        # Outer ring
        cv2.circle(img, (px, py), r_cursor, C_CURSOR, lw_cursor)

        # Dwell arc
        dwell_pct = hand.get("point_dwell_pct", 0.0)
        if 0.0 < dwell_pct < 1.0:
            cv2.ellipse(img, (px, py), (r_cursor, r_cursor), -90,
                        0, int(360 * dwell_pct), C_CURSOR_DWELL, _t(3, s))


def _draw_gaze_panel(img: np.ndarray, bodies: list[dict], frame_w: int, s: float):
    """Top-right panel: one row per body — body facing (BF) and head facing (HF)."""
    fscale  = 0.50 * s
    thick   = _t(1, s)
    row_h   = round(22 * s)
    y0      = round(28 * s)
    gap     = round(8  * s)
    x_right = frame_w - round(12 * s)

    for i, body in enumerate(bodies):
        bid     = body.get("id", "?")
        hf      = body.get("head_facing", False)
        bf      = body.get("body_facing", False)
        hf_conf = body.get("head_facing_conf", 0.0)
        bf_conf = body.get("body_facing_conf", 0.0)
        y = y0 + i * row_h

        hf_txt = f"HF:{hf_conf:.0%}"
        bf_txt = f"BF:{int(bf_conf * 100):+d}"
        b_txt  = f"B{bid}"

        (hw,  _), _ = cv2.getTextSize(hf_txt, FONT, fscale, thick)
        (bfw, _), _ = cv2.getTextSize(bf_txt, FONT, fscale, thick)
        (bw,  _), _ = cv2.getTextSize(b_txt,  FONT, fscale, thick)

        x = x_right - hw
        cv2.putText(img, hf_txt, (x, y), FONT, fscale,
                    C_GAZE_ON if hf else C_GAZE_OFF, thick)
        x -= bfw + gap
        cv2.putText(img, bf_txt, (x, y), FONT, fscale,
                    C_GAZE_ON if bf else C_GAZE_OFF, thick)
        x -= bw + gap
        cv2.putText(img, b_txt, (x, y), FONT, fscale, C_BODY_LABEL, thick)


def _draw_dial(img: np.ndarray, hands: list[dict], s: float) -> None:
    """Render the dial indicator for any hand with dial_active=True."""
    for hand in hands:
        if not hand.get("dial_active"):
            continue
        lm = hand.get("lmList", [])
        if len(lm) < 21:
            continue

        tx, ty = lm[4][0],  lm[4][1]   # thumb tip
        px, py = lm[20][0], lm[20][1]  # pinky tip
        mx, my = (tx + px) // 2, (ty + py) // 2

        # Axis line thumb → pinky
        cv2.line(img, (tx, ty), (px, py), C_DIAL, _t(2, s))
        cv2.circle(img, (tx, ty), _t(5, s), C_DIAL, cv2.FILLED)
        cv2.circle(img, (px, py), _t(5, s), C_DIAL, cv2.FILLED)

        # Circular dial face centred between thumb and pinky
        r = _t(32, s)
        cv2.circle(img, (mx, my), r, C_DIAL, _t(2, s))

        # Needle — rotates with the thumb-pinky angle
        ang = math.radians(hand.get("dial_angle", 0.0))
        nx  = mx + round(r * math.cos(ang))
        ny  = my + round(r * math.sin(ang))
        cv2.line(img, (mx, my), (nx, ny), (255, 255, 255), _t(2, s))
        cv2.circle(img, (mx, my), _t(3, s), (255, 255, 255), cv2.FILLED)

        # Accumulated rotation text beside the dial
        acc = hand.get("dial_accumulated", 0.0)
        cv2.putText(img, f"{acc:+.0f}°",
                    (mx + r + _t(6, s), my + _t(5, s)),
                    FONT, 0.55 * s, C_DIAL, _t(1, s), cv2.LINE_AA)


def _draw_swipe_flash(
    img: np.ndarray,
    swipe_flash: tuple[float, str] | None,
    s: float,
) -> None:
    """Draw a fading undo/redo indicator centred on screen."""
    if swipe_flash is None:
        return
    event_time, direction = swipe_flash
    age = time.monotonic() - event_time
    if age >= SWIPE_FLASH_SECS:
        return

    alpha = max(0.0, 1.0 - age / SWIPE_FLASH_SECS)
    color = tuple(int(c * alpha) for c in C_SWIPE)

    text    = "◄◄ UNDO" if direction == "left" else "REDO ►►"
    fscale  = 2.2 * s
    thick   = _t(3, s)
    h, w    = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, fscale, thick)
    cx = w // 2
    cy = h // 2
    cv2.putText(img, text, (cx - tw // 2, cy + th // 2),
                FONT, fscale, color, thick, cv2.LINE_AA)


def draw_frame(
    img: np.ndarray,
    hands:  list[dict],
    bodies: list[dict],
    fps: float = 0.0,
    source_name: str = "Webcam",
    training_mode: bool = False,
    collector_info: dict | None = None,
    debug: bool = False,
    show_instructions: bool = True,
    display_scale: tuple[float, float] = (1.0, 1.0),
    zone_states: dict[str, bool] | None = None,
    swipe_flash: tuple[float, str] | None = None,
) -> np.ndarray:
    h, w = img.shape[:2]
    s = w / 1280.0
    sx, sy = display_scale

    # ---- Pointing zones + cursor -----------------------------------------
    _draw_pointing_zones(img, hands, sx, sy, s, zone_states or {})

    # ---- Dial ------------------------------------------------------------
    _draw_dial(img, hands, s)

    # ---- Swipe flash -----------------------------------------------------
    _draw_swipe_flash(img, swipe_flash, s)

    # ---- Bodies ---------------------------------------------------------
    for body in bodies:
        bid          = body.get("id", "?")
        bx, by, bw_, bh = body["bbox"]

        if debug:
            _draw_pose_skeleton(img, body["lmList"], s)
            pad = round(10 * s)
            cv2.rectangle(img, (bx - pad, by - pad),
                          (bx + bw_ + pad, by + bh + pad), C_BODY_BOX, 1)

        lms = body["lmList"]
        if _SHOULDER_L < len(lms) and lms[_SHOULDER_L][3] >= 0.5:
            lx, ly = lms[_SHOULDER_L][0], lms[_SHOULDER_L][1]
        else:
            lx, ly = bx, by
        cv2.putText(img, f"B{bid}",
                    (lx - round(10 * s), ly - round(12 * s)),
                    FONT, 0.7 * s, C_BODY_LABEL, _t(2, s))

    # ---- Gaze panel (top-right, one row per body) -----------------------
    _draw_gaze_panel(img, bodies, w, s)

    # ---- Hands ----------------------------------------------------------
    for hand in hands:
        bid   = hand.get("body_id")
        htype = hand.get("type", "?")
        bx, by, bw_, bh = hand["bbox"]

        # MediaPipe handedness is in the un-mirrored convention, so swap for display.
        side_char = "R" if htype == "Left" else "L"
        body_part = f"B{bid}" if bid is not None else "?"
        label     = f"{body_part}-{side_char}"
        box_color = C_HAND_LABEL if bid is not None else C_UNASSIGNED

        _draw_hand_landmarks(img, hand["lmList"], s)

        # Attention gesture: dwell arc or listening ring around wrist
        lm_list      = hand["lmList"]
        wx0, wy0     = lm_list[0][0], lm_list[0][1]
        r_att        = round(28 * s)
        lw_att       = _t(2, s)
        if hand.get("listening"):
            cv2.circle(img, (wx0, wy0), r_att, C_LISTEN_RING, lw_att)
        else:
            pct = hand.get("attention_dwell_pct", 0.0)
            if pct > 0.0:
                cv2.ellipse(img, (wx0, wy0), (r_att, r_att), -90,
                            0, int(360 * pct), C_DWELL_ARC, lw_att)

        # Highlight only the active hand for recording
        if hand.get("is_active_recording") and collector_info:
            is_rec    = collector_info.get("is_recording", False)
            rec_color = C_RECORD_LIVE if is_rec else C_RECORD_IDLE
            pad       = round(20 * s)
            cv2.rectangle(img, (bx - pad, by - pad),
                          (bx + bw_ + pad, by + bh + pad), rec_color, _t(3, s))

        if debug:
            pad = round(15 * s)
            cv2.rectangle(img, (bx - pad, by - pad),
                          (bx + bw_ + pad, by + bh + pad), box_color, 1)

        # Hand label (body-side ID) near wrist
        wx, wy = lm_list[0][0], lm_list[0][1]
        cv2.putText(img, label,
                    (wx - round(20 * s), wy + round(20 * s)),
                    FONT, 0.65 * s, box_color, _t(2, s))

        # Gesture classification result
        gesture = hand.get("gesture")
        conf    = hand.get("gesture_conf", 0.0)
        if gesture:
            g_txt   = f"{gesture}  {conf:.0%}"
            g_color = C_LISTEN_RING if hand.get("listening") else C_HAND_LABEL
            cv2.putText(img, g_txt,
                        (wx - round(20 * s), wy + round(44 * s)),
                        FONT, 0.6 * s, g_color, _t(2, s))

    # ---- FPS + source ---------------------------------------------------
    debug_tag = "  DEBUG" if debug else ""
    cv2.putText(img, f"FPS:{fps:.0f}  {source_name}{debug_tag}",
                (round(10 * s), round(28 * s)),
                FONT, 0.65 * s, C_FPS, _t(2, s))

    # ---- Training overlay -----------------------------------------------
    if training_mode:
        info   = collector_info or {}
        lbl    = info.get("active_label") or "—"
        sc     = info.get("session_count", 0)
        tc     = info.get("total_count",   0)
        is_rec = info.get("is_recording",  False)

        cv2.putText(img, f"TRAINING: {lbl}",
                    (round(10 * s), round(58 * s)),
                    FONT, 0.7 * s, C_TRAIN, _t(2, s))
        cv2.putText(img, f"session: {sc}   total: {tc}",
                    (round(10 * s), round(84 * s)),
                    FONT, 0.65 * s, C_TRAIN, _t(2, s))

        if is_rec:
            cv2.circle(img, (w - round(22 * s), round(60 * s)),
                       round(9 * s), C_RECORD_LIVE, cv2.FILLED)
            cv2.putText(img, "REC",
                        (w - round(60 * s), round(66 * s)),
                        FONT, 0.5 * s, C_RECORD_LIVE, 1)

    # ---- Instructions ---------------------------------------------------
    if show_instructions:
        line = "Q:quit  K:train  L:label  S:single  C:hold=rec  X:undo  D:debug  I:hide"
        cv2.putText(img, line,
                    (round(10 * s), h - round(12 * s)),
                    FONT_PLAIN, 1.1 * s, C_INFO, _t(1, s))

    return img
