# Gestural Control — Development Log

---

## 2026-05-27 — Parallel detection + body-detection stride

**Files:** `config.py`, `main.py`

At ~10 FPS the bottleneck was two sequential neural-network inference calls
blocking the main thread (~15–25 ms hand + ~20–40 ms pose = 35–65 ms/frame).

**What changed:**
- `ThreadPoolExecutor(max_workers=2)` runs `HandLandmarker` and
  `PoseLandmarker` concurrently on body-detect frames so their inference times
  overlap rather than stack.  On skip frames only hand detection runs.
- `BODY_DETECTION_STRIDE = 2` (config): pose detection fires every 2nd frame.
  The `BodyTracker`'s velocity prediction keeps body positions accurate on
  skipped frames; `_last_bodies` is reused directly.  Set to 1 to detect every
  frame.
- Expected result on an i7 8th-gen: ~20–25 FPS vs ~10 FPS before.

---

## 2026-05-27 — Listening window keep-alive + gesture vote smoothing

**Files:** `config.py`, `gesture_classifier.py`, `attention_detector.py`, `main.py`

Two related stability issues: (1) the listening window could expire while the
user was mid-gesture after switching from the open-palm wake; (2) single-frame
misclassifications could reset the gesture dwell timer, making recognition feel
jittery.

**What changed:**
- `AttentionDetector.keep_alive(hand_id)`: resets the listening window expiry
  back to the full `ATTENTION_LISTEN_SECS` whenever the hand is still actively
  pointing or has a recognised gesture.  Called from `main.py` each frame.
- `_GestureState` now buffers the last `GESTURE_VOTE_FRAMES` (5) raw
  predictions.  The majority label (>50% of the window) feeds the existing
  dwell stabiliser.  A single-frame misclassification can no longer reset the
  dwell timer; at least 3/5 frames must agree before the stabiliser sees a
  change.  Mean confidence of the winning votes is used for display.

---

## 2026-05-27 — Dwell-click pointing gesture

**Files:** `config.py`, `pointing_detector.py` (new), `overlay.py`, `main.py`

First dynamic gesture: point with the index finger at a fixed on-screen zone
and hold for 0.8 s to fire a click event.  Gives a spatial, hands-free way to
select between options (e.g. switching light scenes, toggling zones).

**What changed:**
- `config.py` adds `POINT_DIRECT_IF_HEAD_FACING`, `POINT_DWELL_SECS`,
  `POINT_CURSOR_RADIUS`, and `POINT_ZONES` (six default zones laid out across
  the frame).
- `pointing_detector.py` (new): geometric pointing detection (index tip above
  PIP, other three fingers curled); per-hand dwell timer per zone; writes
  `pointing`, `point_pos`, `point_zone`, `point_dwell_pct`, `point_fired` into
  each hand dict.  Activation is self-triggered when `head_facing` is True
  (configurable via `POINT_DIRECT_IF_HEAD_FACING`); falls back to requiring the
  open-palm listening window otherwise.
- `overlay.py` renders the zone grid (grey at rest, yellow on hover, cyan on
  fire) and a crosshair + dwell arc at the index fingertip.
- `main.py` instantiates `PointingDetector`, calls it after `AttentionDetector`,
  and prints `[POINT] clicked: <zone>` to the terminal on each dwell completion.

---

Changes are listed newest-first. Each entry notes **what** changed and **why**.
Entries marked `[?]` still need a motivation note — ask the user at the next opportunity.

---

## 2026-05-27 — Overlay scaling with display resolution

**Files:** `overlay.py`, `main.py`

Before this change the overlay (text, circles, skeleton lines) was drawn at
camera resolution (1280×720) and then upscaled by the OS/OpenCV to fill the
window.  On a large display this made text and lines look blocky and
disproportionately small relative to the video.

**What changed:**
- `main.py` upscales the captured frame to the current window size with
  `cv2.resize` (bilinear) before calling `draw_frame`, and scales all
  landmark/bbox pixel coordinates to match via `_scale_for_display()`.
- `overlay.py` now derives a scale factor `s = frame_width / 1280` and
  applies it to every hardcoded size and position (font scales, line widths,
  circle radii, text offsets).  A helper `_t(n, s)` rounds and clamps to 1.
- The displayed frame is already at window resolution, so OpenCV shows it
  pixel-perfect without a second scale pass.

---

## 2026-05-27 — Low-light CLAHE preprocessing

**Files:** `config.py`, `main.py`

MediaPipe's landmark detectors degrade significantly when mean frame brightness
is low — landmarks become unreliable, causing tracking dropout and ID jumps.

**What changed:**
- `main.py` computes per-frame mean luminance and, when it falls below
  `LOW_LIGHT_BRIGHTNESS_GATE` (default 80/255), applies CLAHE to the L channel
  of the LAB colour space.  This boosts local contrast without saturating
  bright regions.
- The enhanced frame is used for both detection and display.
- `config.py` exposes `LOW_LIGHT_COMPENSATION`, `LOW_LIGHT_BRIGHTNESS_GATE`,
  `LOW_LIGHT_CLAHE_CLIP`, `LOW_LIGHT_CLAHE_GRID`.

---

## 2026-05-27 — Body deduplication (ghost-track suppression)

**Files:** `config.py`, `body_detector.py`, `body_tracker.py`

When a person's arm overlaps their torso and MediaPipe briefly loses and
re-detects the pose, two coexisting body IDs would appear for the same person.
Hands assigned to the ghost ID would then jump IDs or lose the listening window
mid-gesture.

**What changed (two layers):**
- **Pre-tracker** (`body_detector.py`): `_dedup_same_frame()` drops duplicate
  pose detections within the same frame.  When two centres are within
  `BODY_DEDUP_DISTANCE_PX` the detection with fewer visible landmarks is
  removed before it reaches the tracker.
- **Post-tracker** (`body_tracker.py`): `_dedup_ghosts()` runs after every
  `update()`.  A track younger than `BODY_DEDUP_MAX_GHOST_AGE` frames that
  overlaps a track at least `BODY_DEDUP_MIN_AGE_DIFF` frames older is retired
  as a ghost; its observation is transferred to the survivor so the older ID
  stays alive.

---

## 2026-05-27 — Tracking stability + FPS-adaptive smoothing

**Files:** `config.py`, `hand_tracker.py`, `body_tracker.py`

Fluctuating FPS caused inconsistent smoothing (at 60 fps the EMA alpha 0.5
applied twice as often as at 30 fps, making landmarks feel jittery at high
frame rates).  Occlusion also caused ID jumps when a detection re-appeared
slightly outside the fixed matching gate.

**What changed:**
- Replaced `LANDMARK_SMOOTH_ALPHA` (fixed per-frame weight) with
  `LANDMARK_SMOOTH_TAU_SECS` (time constant).  Alpha is now computed as
  `1 − exp(−dt / tau)` each frame, giving consistent smoothing in real time
  regardless of FPS.
- Both trackers expand the matching gate by `TRACKER_MISSING_GATE_PX` per
  frame a track has been absent, and extend velocity prediction over up to 3
  missed frames.  This allows a track to re-attach after brief occlusion
  instead of spawning a new ID.
- `TRACKER_MAX_MISSING_FRAMES` raised 8 → 10; `BODY_BASE_MATCH_DISTANCE_PX`
  raised 150 → 180.

---

## 2026-05-27 — Window aspect-ratio enforcement

**Files:** `main.py`

The OpenCV window could be freely resized to any aspect ratio, stretching the
video feed.

**What changed:**
- Each frame, `cv2.getWindowImageRect` detects whether the window was resized
  by the user.  When it was, the dimension that changed less is corrected to
  maintain the camera's native aspect ratio and `cv2.resizeWindow` is called.

---

## 2026-05-27 — Always-on gestures (thumbs up / thumbs down)

**Files:** `config.py`, `gesture_classifier.py`

Thumbs-up and thumbs-down are intended as universal control signals.
Requiring the open-palm wake gesture before they are recognised would make
them impractical as quick-access commands.

**What changed:**
- `ALWAYS_ON_GESTURES` frozenset in `config.py` lists gestures that bypass the
  listening-window requirement.
- `gesture_classifier.py` runs inference on every visible hand (not just
  listening ones) but suppresses results for non-always-on gestures when the
  hand is not listening, so the stabiliser only tracks always-on candidates
  during idle state.
- `overlay.py` shows always-on gesture labels in yellow (vs green for
  listening-window gestures) so the two paths are visually distinct.

---

## 2026-05-27 — Real-time gesture classifier

**Files:** `gesture_classifier.py` (new), `main.py`

After training, the model needed to be loaded and run per-frame to classify
gestures during live use.

**What changed:**
- `GestureClassifier` loads the sklearn pipeline from `trained_model/` and
  calls `_extract_features` (shared with the collector) each frame.
- A per-hand `_GestureState` stabiliser applies time-based hysteresis: a
  gesture must be held for `GESTURE_DWELL_UP_SECS` before it fires, and absent
  for `GESTURE_DWELL_DOWN_SECS` before it clears.
- Classification is skipped for hands that are not in a listening window
  (except always-on gestures, added later).
- `main.py` loads the classifier at startup; if no model exists it prints a
  message and continues without it.

---

## 2026-05-27 — train.py: quality check, MLP training, outlier review

**Files:** `train.py` (new)

A repeatable, single-command workflow was needed to go from raw CSV samples to
a deployed model.

**What changed:**
- `quality_check()` auto-removes near-zero (missing-landmark) samples and
  surfaces IQR outliers for interactive review.
- Outlier visualiser shows 5 normal reference skeletons and the outlier side by
  side; magenta dots mark the flagged landmarks; plain-language explanation
  below each sample ("thumb-cmc z: −0.034 — typical range −0.065 to −0.038 —
  slightly higher than typical").
- The review window reuses a single matplotlib figure across all outliers
  (updated in place) instead of opening a new window per sample.
- Buttons: Keep / Remove / Remove all remaining / Skip remaining.
  "Remove all remaining" prints per-label outlier counts before acting.
- `train_and_report()` fits a `Pipeline([StandardScaler, MLPClassifier(128,64)])`
  with stratified k-fold CV and prints a classification report.
- Model and label list saved to `trained_model/`.

---

## 2026-05-27 — Attention gesture (open-palm wake word)

**Files:** `attention_detector.py` (new), `config.py`, `main.py`, `overlay.py`

The previous arm-raise activation was incompatible with gestures like
thumbs-down (which require the arm to be below the elbow).  A wake-word
analogy — hold an open palm toward the camera — decouples activation from
gesture execution.

**What changed:**
- `AttentionDetector` detects an open palm geometrically (fingertip above PIP
  joint in y for all four fingers) and starts a time-based dwell timer.
- Required dwell time shortens with gaze context:
  - No gaze: `ATTENTION_DWELL_NO_GAZE` = 1.5 s
  - Body facing: `ATTENTION_DWELL_BODY_GAZE` = 0.8 s
  - Head + body facing: `ATTENTION_DWELL_FULL_GAZE` = 0.3 s
- On completion a listening window of `ATTENTION_LISTEN_SECS` = 4 s opens.
- `overlay.py` draws a dwell arc (building up) and a solid ring (listening).
- `main.py` uses `_resolve_active_hand()` to pick the highest-scoring
  listening hand for training and gesture classification.

---

## 2026-05-27 — Training collector: buffered continuous recording

**Files:** `training_collector.py` (rewrite)

The original collector wrote every continuous-recording sample to disk
immediately, causing frame-rate hitches during recording.

**What changed:**
- Continuous samples are buffered in `_burst_buffer` (in memory) during
  recording.
- `stop_continuous()` flushes the buffer to disk in one batch write.
- `delete_last()` can clear the buffer before it is flushed if the recording
  was not yet committed.

---

## [earlier] Core detection / tracking / assignment pipeline

**Files:** `hand_detector.py`, `body_detector.py`, `hand_tracker.py`,
`body_tracker.py`, `hand_assignment.py`, `gaze_detector.py`,
`camera_source.py`, `config.py`, `main.py`, `overlay.py`

Initial build of the multi-person gesture control system.

- MediaPipe Tasks API (`HandLandmarker`, `PoseLandmarker`) for detection.
- `HandTracker` / `BodyTracker`: velocity-predicted EMA-smoothed identity
  tracking with stable integer IDs.
- `assign_hands_to_bodies`: matches each hand to the nearest body by wrist
  proximity.
- `GazeDetector`: body-facing (shoulder orientation) and head-facing (nose vs
  ear visibility) signals used to gate attention dwell times.
- `CameraSource`: transparent Kinect / webcam fallback.
