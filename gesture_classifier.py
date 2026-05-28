"""
Real-time gesture classifier.

Loads the trained sklearn pipeline from trained_model/ and runs per-frame
inference on hands that are in their listening window.

Each hand dict gets two new keys after classify() is called:
    hand["gesture"]      : str | None  — stabilised gesture label, or None
    hand["gesture_conf"] : float       — classifier confidence (0.0–1.0)
"""

from __future__ import annotations
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import joblib

from config import (
    MODEL_DIR,
    GESTURE_CONFIDENCE_THRESHOLD,
    GESTURE_DWELL_UP_SECS,
    GESTURE_DWELL_DOWN_SECS,
    GESTURE_VOTE_FRAMES,
    ALWAYS_ON_GESTURES,
    HAND_GRACE_FRAMES,
)
from training_collector import _extract_features


# ---------- Per-hand gesture stabiliser --------------------------------------

class _GestureState:
    """Rolling-vote smoothing followed by time-based hysteresis.

    A short vote window prevents a single-frame misclassification from
    resetting the dwell timer.  The majority label (>50% of the window)
    feeds into the existing dwell stabiliser.
    """

    def __init__(self):
        self.label: str | None = None
        self.conf:  float      = 0.0
        self._candidate:       str | None = None
        self._candidate_since: float      = 0.0
        self._drop_since:      float      = 0.0
        self._vote_window: deque = deque(maxlen=GESTURE_VOTE_FRAMES)

    def _voted(self, raw_label: str | None, raw_conf: float) -> tuple[str | None, float]:
        """Return the majority-vote label and its mean confidence."""
        self._vote_window.append((raw_label, raw_conf))
        counts:   dict[str, int]   = {}
        conf_sum: dict[str, float] = {}
        for lbl, c in self._vote_window:
            if lbl is not None:
                counts[lbl]   = counts.get(lbl, 0) + 1
                conf_sum[lbl] = conf_sum.get(lbl, 0.0) + c
        if not counts:
            return None, 0.0
        best_lbl = max(counts, key=counts.__getitem__)
        majority = len(self._vote_window) // 2 + 1
        if counts[best_lbl] < majority:
            return None, 0.0
        return best_lbl, conf_sum[best_lbl] / counts[best_lbl]

    def update(self, raw_label: str | None, raw_conf: float) -> tuple[str | None, float]:
        label, conf = self._voted(raw_label, raw_conf)
        now = time.monotonic()

        if label is None:
            self._candidate       = None
            self._candidate_since = 0.0
            if self.label is not None:
                if self._drop_since == 0.0:
                    self._drop_since = now
                elif now - self._drop_since >= GESTURE_DWELL_DOWN_SECS:
                    self.label       = None
                    self.conf        = 0.0
                    self._drop_since = 0.0
            return self.label, self.conf

        self._drop_since = 0.0

        if label == self.label:
            self.conf       = conf
            self._candidate = None
            return self.label, self.conf

        # New candidate — must be held for GESTURE_DWELL_UP_SECS
        if label != self._candidate:
            self._candidate       = label
            self._candidate_since = now

        if now - self._candidate_since >= GESTURE_DWELL_UP_SECS:
            self.label      = self._candidate
            self.conf       = conf
            self._candidate = None

        return self.label, self.conf


# ---------- Public classifier -------------------------------------------------

class GestureClassifier:
    """
    Call classify(hands) each frame.
    Only hands with hand["listening"] == True are classified.
    Writes hand["gesture"] and hand["gesture_conf"] into every hand dict.
    """

    def __init__(self):
        model_dir   = Path(MODEL_DIR)
        model_path  = model_dir / "gesture_model.pkl"
        labels_path = model_dir / "labels.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {model_path}\n"
                "Run train.py first."
            )

        self._pipeline: object = joblib.load(model_path)
        self._labels: list[str] = json.loads(labels_path.read_text())
        self._states: dict[int, _GestureState] = {}
        self._frame_idx  = 0
        self._last_seen: dict[int, int] = {}

    # ------------------------------------------------------------------
    def classify(self, hands: list[dict]) -> None:
        self._frame_idx += 1
        seen: set[int] = set()

        for hand in hands:
            hid       = hand.get("id")
            listening = hand.get("listening", False)

            if hid is not None:
                seen.add(hid)
                self._last_seen[hid] = self._frame_idx
                if hid not in self._states:
                    self._states[hid] = _GestureState()

            features = _extract_features(hand)
            if features is None:
                hand["gesture"]      = None
                hand["gesture_conf"] = 0.0
                if hid is not None:
                    self._states[hid].update(None, 0.0)
                continue

            X     = np.array(features, dtype=np.float32).reshape(1, -1)
            proba = self._pipeline.predict_proba(X)[0]
            best  = int(np.argmax(proba))
            conf  = float(proba[best])
            raw_label = self._labels[best] if conf >= GESTURE_CONFIDENCE_THRESHOLD else None

            # Outside a listening window, suppress all gestures except always-on
            # ones so the stabiliser only tracks e.g. "thumbs down".
            if not listening and raw_label not in ALWAYS_ON_GESTURES:
                raw_label = None

            if hid is not None:
                label, conf = self._states[hid].update(raw_label, conf)
            else:
                label = raw_label

            if listening or label in ALWAYS_ON_GESTURES:
                hand["gesture"]      = label
                hand["gesture_conf"] = conf
            else:
                hand["gesture"]      = None
                hand["gesture_conf"] = 0.0

        # Grace period: inject None votes for absent hands so the dwell-down
        # timer clears gestures naturally rather than needing immediate state deletion.
        for hid, state in self._states.items():
            if hid not in seen:
                state.update(None, 0.0)

        # Purge states only after the grace period expires
        gone = [hid for hid in self._states
                if self._frame_idx - self._last_seen.get(hid, 0) > HAND_GRACE_FRAMES]
        for hid in gone:
            del self._states[hid]
            self._last_seen.pop(hid, None)

    @property
    def labels(self) -> list[str]:
        return list(self._labels)
