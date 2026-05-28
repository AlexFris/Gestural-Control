"""
GestureControl — entry point.

Run:
    python main.py
    python main.py --webcam       # force webcam even if Kinect is connected

Keyboard controls (always):
    Q / ESC   quit
    D         toggle debug overlay
    I         toggle instruction strip

Training mode (K to toggle):
    K         enter/leave training mode  (prompts for a label name on entry)
    L         change active label while in training mode
    S         record one sample from the visible hand
    C         hold to record continuously; release to stop
    X         undo last sample (single) or last continuous burst
"""

from __future__ import annotations
import argparse
import time
import cv2
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

from config             import (DISPLAY_WIDTH, DISPLAY_HEIGHT,
                                CAMERA_WIDTH, CAMERA_HEIGHT, DATASET_DIR,
                                LOW_LIGHT_COMPENSATION, LOW_LIGHT_BRIGHTNESS_GATE,
                                LOW_LIGHT_CLAHE_CLIP, LOW_LIGHT_CLAHE_GRID,
                                BODY_DETECTION_STRIDE)
from camera_source      import CameraSource
from hand_detector      import HandDetector
from body_detector      import BodyDetector
from hand_tracker       import HandTracker
from body_tracker       import BodyTracker
from hand_assignment    import assign_hands_to_bodies
from attention_detector  import AttentionDetector
from gaze_detector       import GazeDetector
from gesture_classifier  import GestureClassifier
from pointing_detector   import PointingDetector
from dial_detector       import DialDetector
from swipe_detector      import SwipeDetector
from volume_control      import VolumeController
from training_collector  import TrainingCollector
from overlay             import draw_frame

# How long (seconds) C must be absent before we consider the key released
_C_RELEASE_TIMEOUT = 0.35


def parse_args():
    p = argparse.ArgumentParser(description="GestureControl")
    p.add_argument("--webcam", action="store_true",
                   help="Force webcam even if Kinect is connected")
    return p.parse_args()


def _resolve_active_hand(hands: list[dict]) -> dict | None:
    """Return the listening hand with the highest score; None if none are listening."""
    listening = [h for h in hands if h.get("listening", False)]
    if not listening:
        return None
    return max(listening, key=lambda h: h.get("score", 0.0))


def _scale_for_display(items: list[dict], sx: float, sy: float) -> list[dict]:
    """Shallow-copy hand/body dicts with pixel coords scaled to display resolution."""
    scaled = []
    for item in items:
        d = dict(item)
        bx, by, bw, bh = d["bbox"]
        d["bbox"]   = (round(bx * sx), round(by * sy),
                       round(bw * sx), round(bh * sy))
        d["center"] = (round(d["center"][0] * sx), round(d["center"][1] * sy))
        d["lmList"] = [[round(p[0] * sx), round(p[1] * sy), *p[2:]]
                       for p in d["lmList"]]
        scaled.append(d)
    return scaled


def _prompt_label(collector: TrainingCollector):
    """List existing gestures, then ask for a label name and set it."""
    dataset_dir = Path(DATASET_DIR)
    if dataset_dir.exists():
        existing = sorted(d.name for d in dataset_dir.iterdir() if d.is_dir())
        if existing:
            print("Existing gestures:")
            for name in existing:
                n = 0
                for f in (dataset_dir / name).glob("session_*.csv"):
                    with open(f) as fp:
                        n += sum(1 for ln in fp if ln.strip())
                print(f"  {name}  ({n} samples)")
        else:
            print("(no gestures recorded yet)")
    try:
        label = input("Gesture label name: ").strip()
    except EOFError:
        return
    if label:
        collector.set_label(label)
    else:
        print("[COLLECTOR] No label entered — unchanged.")


def main():
    args = parse_args()

    print("Initialising detectors …")
    hand_detector = HandDetector()
    body_detector = BodyDetector()
    hand_tracker  = HandTracker()
    body_tracker  = BodyTracker()
    attention_detector = AttentionDetector()
    gaze_detector      = GazeDetector()
    pointing_detector  = PointingDetector()
    dial_detector      = DialDetector()
    swipe_detector     = SwipeDetector()
    volume_controller  = VolumeController()
    collector          = TrainingCollector()

    try:
        gesture_classifier = GestureClassifier()
        print(f"Gesture model loaded  ({len(gesture_classifier.labels)} classes: "
              f"{', '.join(gesture_classifier.labels)})")
    except FileNotFoundError:
        gesture_classifier = None
        print("No gesture model found — run train.py to enable classification.")

    training_mode     = False
    debug             = False
    show_instructions = True
    c_last_seen       = 0.0   # timestamp of last C keypress (for release detection)
    _last_swipe: tuple[float, str] | None = None

    with CameraSource(force_webcam=args.webcam) as cam:
        print(f"Camera ready: {cam.source_name}")
        print("Press Q or ESC to quit.  D = debug.  I = hide instructions.  "
              "K = training mode.")

        cam_aspect = CAMERA_WIDTH / CAMERA_HEIGHT
        cv2.namedWindow("GestureControl", cv2.WINDOW_NORMAL)
        if DISPLAY_WIDTH and DISPLAY_HEIGHT:
            scale  = min(DISPLAY_WIDTH / CAMERA_WIDTH, DISPLAY_HEIGHT / CAMERA_HEIGHT)
            init_w = int(CAMERA_WIDTH * scale)
            init_h = int(CAMERA_HEIGHT * scale)
            cv2.resizeWindow("GestureControl", init_w, init_h)
        else:
            init_w, init_h = CAMERA_WIDTH, CAMERA_HEIGHT
        prev_win_w, prev_win_h = init_w, init_h

        clahe = cv2.createCLAHE(
            clipLimit=LOW_LIGHT_CLAHE_CLIP,
            tileGridSize=(LOW_LIGHT_CLAHE_GRID, LOW_LIGHT_CLAHE_GRID),
        ) if LOW_LIGHT_COMPENSATION else None

        prev_time = time.time()
        _body_stride_idx  = 0       # cycles 0…BODY_DETECTION_STRIDE-1
        _last_bodies: list[dict] = []

        with ThreadPoolExecutor(max_workers=2) as executor:
            for color, *_ in cam.frames():
                timestamp_ms = int(time.time() * 1000)
                hand_detector.set_timestamp(timestamp_ms)
                body_detector.set_timestamp(timestamp_ms)

                # ---- Low-light compensation ---------------------------------
                if clahe is not None:
                    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                    if gray.mean() < LOW_LIGHT_BRIGHTNESS_GATE:
                        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
                        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                        color = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

                # ---- Detection (parallel; body every Nth frame) -------------
                _body_stride_idx = (_body_stride_idx + 1) % BODY_DETECTION_STRIDE
                if _body_stride_idx == 0:
                    fut_h  = executor.submit(hand_detector.detect, color)
                    fut_b  = executor.submit(body_detector.detect, color)
                    hands       = fut_h.result()
                    bodies_raw  = fut_b.result()
                    body_tracker.update(bodies_raw)
                    _last_bodies = bodies_raw
                else:
                    hands = hand_detector.detect(color)

                bodies = _last_bodies

                # ---- Hand tracking ------------------------------------------
                hand_tracker.update(hands)

                # ---- Assignment ---------------------------------------------
                assign_hands_to_bodies(hands, bodies)

                # ---- Gaze ---------------------------------------------------
                gaze_detector.detect(bodies)

                # ---- Attention gesture (open palm → listening window) -------
                attention_detector.detect(hands, bodies)

                # ---- Gesture classification ---------------------------------
                if gesture_classifier is not None:
                    gesture_classifier.classify(hands)

                # ---- Dial gesture (runs before pointing so pointing can see dial_active) --
                dial_detector.detect(hands)
                for h in hands:
                    delta = h.get("dial_delta", 0.0)
                    if h.get("dial_active") and abs(delta) > 0.1:
                        if volume_controller.available:
                            new_vol = volume_controller.adjust(delta)
                            print(f"[DIAL] delta={delta:+.1f}°  "
                                  f"total={h['dial_accumulated']:+.0f}°  "
                                  f"vol={new_vol:.0f}%")
                        else:
                            print(f"[DIAL] delta={delta:+.1f}°  "
                                  f"total={h['dial_accumulated']:+.0f}°")

                # ---- Pointing + dwell-click ---------------------------------
                pointing_detector.detect(hands, bodies)
                for h in hands:
                    zone = h.get("point_zone")
                    mode = h.get("point_zone_mode")
                    if h.get("point_fired") and zone:
                        if mode == "toggle":
                            state = "ON" if pointing_detector.zone_states.get(zone) else "OFF"
                            print(f"[POINT] Toggle {state}: {zone}")
                        elif mode == "hold":
                            print(f"[POINT] Hold START: {zone}")
                        else:
                            print(f"[POINT] clicked: {zone}")
                    if h.get("point_hold_release"):
                        print(f"[POINT] Hold RELEASE: {h['point_hold_release']}")

                # ---- Swipe (undo / redo) ------------------------------------
                swipe_detector.detect(hands)
                for h in hands:
                    sw = h.get("swipe")
                    if sw:
                        _last_swipe = (time.monotonic(), sw)
                        label = "Undo" if sw == "left" else "Redo"
                        print(f"[SWIPE] {label} ({sw})")

                # ---- Keep listening window alive while actively engaged -----
                for h in hands:
                    hid = h.get("id")
                    if hid is not None and h.get("listening"):
                        if h.get("pointing") or h.get("gesture") or h.get("swipe"):
                            attention_detector.keep_alive(hid)

                # ---- Active hand --------------------------------------------
                active_hand = _resolve_active_hand(hands)
                for h in hands:
                    h["is_active_recording"] = training_mode and (h is active_hand)

                # ---- Auto-stop continuous if arm lowered --------------------
                if collector.is_continuous and active_hand is None:
                    collector.stop_continuous()

                # ---- Continuous recording tick ------------------------------
                if training_mode:
                    collector.tick(active_hand)

                # ---- C-key release detection --------------------------------
                if (collector.is_continuous
                        and time.time() - c_last_seen > _C_RELEASE_TIMEOUT):
                    collector.stop_continuous()

                # ---- FPS ----------------------------------------------------
                now       = time.time()
                fps       = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                # ---- Scale to display resolution ----------------------------
                if prev_win_w != CAMERA_WIDTH or prev_win_h != CAMERA_HEIGHT:
                    sx       = prev_win_w / CAMERA_WIDTH
                    sy       = prev_win_h / CAMERA_HEIGHT
                    display  = cv2.resize(color, (prev_win_w, prev_win_h),
                                          interpolation=cv2.INTER_LINEAR)
                    hands_d  = _scale_for_display(hands,  sx, sy)
                    bodies_d = _scale_for_display(bodies, sx, sy)
                else:
                    sx, sy   = 1.0, 1.0
                    display  = color
                    hands_d  = hands
                    bodies_d = bodies

                # ---- Draw ---------------------------------------------------
                draw_frame(
                    display, hands_d, bodies_d,
                    fps=fps,
                    source_name=cam.source_name,
                    training_mode=training_mode,
                    collector_info=collector.get_overlay_info() if training_mode else None,
                    debug=debug,
                    show_instructions=show_instructions,
                    display_scale=(sx, sy),
                    zone_states=pointing_detector.zone_states,
                    swipe_flash=_last_swipe,
                )

                cv2.imshow("GestureControl", display)

                # ---- Enforce aspect ratio on manual resize ------------------
                rect = cv2.getWindowImageRect("GestureControl")
                cw, ch = rect[2], rect[3]
                if cw > 0 and ch > 0 and (cw != prev_win_w or ch != prev_win_h):
                    if abs(cw - prev_win_w) >= abs(ch - prev_win_h):
                        ch = round(cw / cam_aspect)
                    else:
                        cw = round(ch * cam_aspect)
                    cv2.resizeWindow("GestureControl", cw, ch)
                    prev_win_w, prev_win_h = cw, ch

                # ---- Keyboard -----------------------------------------------
                key = cv2.waitKey(1) & 0xFF

                if key in (ord('q'), 27):
                    break

                elif key == ord('d'):
                    debug = not debug

                elif key == ord('i'):
                    show_instructions = not show_instructions

                elif key == ord('k'):
                    training_mode = not training_mode
                    if training_mode:
                        print("Training mode ON")
                        _prompt_label(collector)
                    else:
                        collector.stop_continuous()
                        print("Training mode OFF")

                elif key == ord('l') and training_mode:
                    _prompt_label(collector)

                elif key == ord('s') and training_mode:
                    ok = collector.record_single(active_hand)
                    if ok:
                        info = collector.get_overlay_info()
                        print(f"[REC] '{info['active_label']}' — "
                              f"session: {info['session_count']}  "
                              f"total: {info['total_count']}")

                elif key == ord('c') and training_mode:
                    c_last_seen = time.time()
                    if not collector.is_continuous and active_hand is not None:
                        collector.start_continuous()
                        print(f"[REC] Continuous → '{collector.active_label}'")

                elif key == ord('x') and training_mode:
                    msg = collector.delete_last()
                    print(f"[UNDO] {msg}")

                # Update C timestamp every frame it is held
                if key == ord('c'):
                    c_last_seen = time.time()

    hand_detector.close()
    body_detector.close()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
