# =============================================================================
# Central configuration — change values here, nowhere else
# =============================================================================

# ---------- People / hands ---------------------------------------------------
MAX_PEOPLE = 4          # max simultaneous bodies tracked
MAX_HANDS = MAX_PEOPLE * 2   # passed to HandLandmarker num_hands

# ---------- Camera -----------------------------------------------------------
CAMERA_DEVICE = 0       # webcam index (ignored when Kinect is used)
CAMERA_WIDTH  = 1280
CAMERA_HEIGHT = 720

# ---------- Display window ---------------------------------------------------
# Set DISPLAY_WIDTH/HEIGHT to the desired window size, or 0 to use camera size.
# The window is resizable (cv2.WINDOW_NORMAL) — these are just the initial size.
DISPLAY_WIDTH  = 1920
DISPLAY_HEIGHT = 1080

# ---------- MediaPipe detection thresholds -----------------------------------
HAND_DETECTION_CONFIDENCE  = 0.70
HAND_PRESENCE_CONFIDENCE   = 0.55  # lower than detection — keeps tracked hands alive through brief blur
HAND_TRACKING_CONFIDENCE   = 0.55

POSE_DETECTION_CONFIDENCE  = 0.6
POSE_TRACKING_CONFIDENCE   = 0.6

# ---------- Tracker (HandIdentityTracker / BodyIdentityTracker) --------------
TRACKER_BASE_MATCH_DISTANCE_PX  = 120  # base gate for position matching (wider for fast motion)
TRACKER_MAX_MISSING_FRAMES      = 10   # frames before a track is dropped
TRACKER_VELOCITY_WEIGHT         = 0.6  # how much velocity expands the gate
TRACKER_MISSING_GATE_PX         = 18   # extra gate pixels per missing frame
# How many frames to keep hand interaction state (listening window, dwell timers,
# gesture history) after a hand ID was last seen.  Prevents a 1–2 frame detection
# dropout from resetting all accumulated state.
HAND_GRACE_FRAMES               = 6
# Smoothing: time-constant in seconds for EMA landmark smoothing.
# At 30 fps → alpha≈0.24; at 60 fps → alpha≈0.13; at 15 fps → alpha≈0.42.
# Lower tau = smoother but more lag; raise it if gestures feel sluggish.
LANDMARK_SMOOTH_TAU_SECS        = 0.12

# ---------- Body deduplication (ghost-track suppression) ---------------------
# When two body tracks have centres within BODY_DEDUP_DISTANCE_PX, the younger
# one is a ghost if it is newer than BODY_DEDUP_MAX_GHOST_AGE frames AND the
# other track is at least BODY_DEDUP_MIN_AGE_DIFF frames older.
BODY_DEDUP_DISTANCE_PX   = 100  # max centre distance to consider the same person
BODY_DEDUP_MAX_GHOST_AGE =   8  # ghost candidate must be younger than this (frames)
BODY_DEDUP_MIN_AGE_DIFF  =   8  # minimum age gap (frames) required to trigger dedup

# ---------- Hand-to-body assignment ------------------------------------------
HAND_BODY_MAX_ASSIGN_DISTANCE_PX = 300  # hand ignored if farther than this from every body

# ---------- Arm-raise (kept for potential future use) ------------------------
ARM_VERTICAL_TOLERANCE_DEG = 25   # degrees from vertical counted as "raised"
ARM_FRAMES_NEEDED_UP       = 7    # consecutive frames to activate
ARM_FRAMES_NEEDED_DOWN     = 5    # consecutive frames to deactivate

# ---------- Attention gesture (open palm → listening window) -----------------
ATTENTION_DWELL_NO_GAZE   = 1.5  # seconds — open palm only
ATTENTION_DWELL_BODY_GAZE = 0.8  # seconds — + body facing
ATTENTION_DWELL_FULL_GAZE = 0.3  # seconds — + head + body facing
ATTENTION_LISTEN_SECS     = 4.0  # seconds — listening window duration

# ---------- Gesture stabiliser -----------------------------------------------
GESTURE_DWELL_UP_SECS        = 0.25  # seconds confident before accepting gesture
GESTURE_DWELL_DOWN_SECS      = 0.15  # seconds absent before clearing gesture
GESTURE_CONFIDENCE_THRESHOLD = 0.60  # minimum confidence to consider a classification
CONTROL_CONFIDENCE_THRESHOLD = 0.85  # higher bar for live control outputs
# Rolling vote window: majority of the last N raw predictions must agree before
# the result is fed into the dwell stabiliser.  Prevents a single-frame
# misclassification from resetting the dwell timer.  5 frames ≈ 0.17 s @ 30 fps.
GESTURE_VOTE_FRAMES          = 5

# Gestures recognised without the open-palm attention gesture (always active)
ALWAYS_ON_GESTURES: frozenset = frozenset({"thumbs down", "thumbs up", "dial"})

# ---------- Performance -------------------------------------------------------
# Run body (pose) detection every Nth frame; the BodyTracker's velocity
# prediction keeps body positions accurate on skipped frames.  Set to 1 to
# detect every frame (max quality, max CPU).
BODY_DETECTION_STRIDE = 2

# ---------- Low-light frame preprocessing ------------------------------------
# CLAHE (adaptive contrast) is applied to the L channel when the frame is dark.
# Set LOW_LIGHT_COMPENSATION = False to disable entirely.
LOW_LIGHT_COMPENSATION    = True   # enable adaptive brightness enhancement
LOW_LIGHT_BRIGHTNESS_GATE = 80     # mean luminance (0-255) threshold to trigger CLAHE
LOW_LIGHT_CLAHE_CLIP      = 2.5    # CLAHE clip limit — higher = more aggressive boost
LOW_LIGHT_CLAHE_GRID      = 8      # tile grid size for CLAHE

# ---------- Pointing / dwell-click -------------------------------------------
# Geometric pointing: index finger extended, other three fingers curled.
# When POINT_DIRECT_IF_HEAD_FACING = True, head_facing alone activates pointing
# without the open-palm attention gesture.  Set False to always require wake.
POINT_DIRECT_IF_HEAD_FACING = True

POINT_DWELL_SECS    = 0.8   # seconds a zone must be held to fire a click
POINT_CURSOR_RADIUS = 18    # px at 1280-wide (scaled by overlay)

# Body-relative cursor mapping.
# Instead of using the raw fingertip pixel, the cursor is computed from the
# angle of the arm relative to the body (shoulder midpoint → fingertip vector,
# normalised by shoulder width).  This makes pointing insensitive to where the
# user stands in the frame and maps arm sweep to screen sweep intuitively.
# Set POINT_BODY_RELATIVE = False to revert to raw fingertip pixels.
POINT_BODY_RELATIVE = True
# How many shoulder-widths of lateral / vertical arm movement covers the full
# screen.  Smaller = more sensitive (less movement needed).
POINT_BODY_RANGE_H  = 1.5   # horizontal: 1.5× shoulder-width sweeps full width
POINT_BODY_RANGE_V  = 1.2   # vertical:   1.2× shoulder-width sweeps full height
# EMA time-constant for cursor smoothing (seconds).  Larger = smoother but more lag.
# 0.10 s → alpha ≈ 0.28 @ 30 fps, 0.15 @ 60 fps.
POINT_CURSOR_SMOOTH_TAU = 0.10
# Dead zone radius (px at camera resolution).  EMA alpha is scaled linearly by
# how far the raw cursor moved — within this radius alpha → 0, beyond it alpha is
# unmodified.  Suppresses MediaPipe landmark jitter without adding lag on
# intentional movement.  Increase if the cursor still dances; decrease if it feels sticky.
POINT_CURSOR_DEADZONE_PX = 18
# Seconds the cursor must spend outside a zone before the dwell timer resets.
# Prevents jitter at a zone boundary from resetting an in-progress dwell.
POINT_ZONE_EXIT_GRACE_SECS = 0.18
# Normalised (x, y) position where the cursor appears when pointing activates.
# (0.5, 0.5) = screen centre; (0.5, 0.58) = just below centre.
POINT_CURSOR_HOME = (0.5, 0.58)
# Seconds of continuous non-pointing before the cursor reference and smooth state
# are reset.  Brief jitter (< this value) preserves the cursor position seamlessly.
# Longer deliberate pauses trigger a fresh activation from the new arm position.
POINT_CURSOR_RESET_SECS = 0.75

# Fixed clickable zones — list of (label, mode, x, y, w, h) in camera-resolution px.
# x, y is the top-left corner; w, h are width and height.
# mode:
#   "moment" — fires once on dwell completion, then resets (one-shot commands)
#   "toggle" — first dwell turns ON; cursor must leave before another dwell turns OFF
#   "hold"   — active while cursor stays inside after dwell; releases when cursor leaves
# Adjust labels and positions to match your physical layout.
POINT_ZONES: list[tuple[str, str, int, int, int, int]] = [
    ("Lamp",        "toggle", 160,  120, 200, 150),
    ("Scene A",     "toggle", 560,  120, 200, 150),
    ("Scene B",     "toggle", 960,  120, 200, 150),
    ("Dim Up",      "hold",   160,  440, 200, 150),
    ("Play/Pause",  "moment", 560,  440, 200, 150),
    ("Dim Down",    "hold",   960,  440, 200, 150),
]

# ---------- Dial gesture -----------------------------------------------------
# Activation: claw pose — all fingers moderately curled, thumb-pinky spread wide.
# Distances are normalised by hand_size (wrist → middle-MCP distance).
DIAL_HAND_SIZE_MIN         = 30    # px — reject hands too small/far from camera
DIAL_THUMB_PINKY_MIN_RATIO = 0.62  # thumb-pinky span / hand_size — too low = fist
DIAL_FINGER_REACH_MIN      = 0.55  # wrist-to-tip / hand_size lower bound — too low = fist
DIAL_FINGER_REACH_MAX      = 1.42  # upper bound — too high = extended finger / open palm
# Rotation measurement: thumb-tip → pinky-tip vector angle, delta-tracked.
DIAL_ANGLE_SMOOTH_TAU      = 0.07  # seconds — EMA time constant for angle smoothing
DIAL_DEADZONE_DEG          = 1.5   # degrees — changes smaller than this are zeroed
DIAL_BASE_SPEED_DEG        = 4.0   # degrees/frame — quadratic speed scaling crossover
# Safety exits and stability
DIAL_TRANSLATION_EXIT_PX   = 50    # px/frame wrist jump → exit dial (user repositioning)
DIAL_ENTRY_FRAMES          = 2     # consecutive claw frames required before activation
# Frames the claw pose can be absent before the dial exits.  Prevents brief
# detection dropout mid-rotation from resetting the accumulated value.
# Lower = exits faster when released; higher = more tolerant of mid-rotation dropouts.
DIAL_EXIT_GRACE_FRAMES     = 5
# Seconds after a genuine dial exit during which re-activation resumes from the
# last known accumulated value and angle state instead of starting fresh.
# Handles classifier dropouts longer than DIAL_EXIT_GRACE_FRAMES without losing
# the rotation progress.  Set to 0 to always start fresh on re-activation.
DIAL_RESUME_SECS           = 1.5
# Degrees of (speed-scaled) rotation needed to sweep the full volume range.
# Lower = more sensitive; 500 means one full slow rotation ≈ 70% volume change.
DIAL_VOLUME_SCALE          = 500.0

# ---------- Swipe gesture (undo / redo) --------------------------------------
# A rapid lateral wrist movement fires a swipe when:
#   horizontal displacement ≥ SWIPE_MIN_DISPLACEMENT_PX  (camera-resolution px)
#   mean lateral speed      ≥ SWIPE_MIN_SPEED_PX_S        (px / second)
#   |dx| / total_movement   ≥ SWIPE_DIRECTION_RATIO        (lateral dominance)
# all measured over the last SWIPE_WINDOW_SECS seconds.
SWIPE_WINDOW_SECS         = 0.35   # rolling history window (seconds)
SWIPE_MIN_DISPLACEMENT_PX = 160    # minimum lateral travel (camera px)
SWIPE_MIN_SPEED_PX_S      = 500    # minimum lateral speed  (px/s)
SWIPE_DIRECTION_RATIO     = 0.65   # lateral fraction of total movement
SWIPE_COOLDOWN_SECS       = 1.0    # per-hand silence after a swipe fires
SWIPE_REQUIRE_LISTENING   = True   # only fire within listening window
SWIPE_FLASH_SECS          = 0.8    # on-screen indicator duration (seconds)

# ---------- Paths ------------------------------------------------------------
MODEL_DIR   = "trained_model"
DATASET_DIR = "dataset"
HAND_LANDMARKER_MODEL = "hand_landmarker.task"  # download from MediaPipe
POSE_LANDMARKER_MODEL = "pose_landmarker_lite.task"  # download from MediaPipe
