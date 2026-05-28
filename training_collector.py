"""
Static gesture sample collector.

Label:  set via set_label(name) — called from a terminal prompt in main.py
S key:  record one sample from the active hand (arm must be raised)
C key:  hold to record continuously at CONTINUOUS_FPS samples/sec
X key:  undo — remove last single sample OR entire last continuous burst

Storage layout:
    dataset/<label>/session_YYYYMMDD_HHMMSS.csv
Each row: 63 comma-separated floats
    21 world landmarks × xyz, centred on wrist (lm 0),
    scale-normalised by wrist→middle-MCP (lm 9) distance,
    left-hand samples have x-axis flipped to canonical right-hand form.

Performance note: continuous-mode samples are buffered in memory and
flushed to disk in one batch when stop_continuous() is called.
"""

from __future__ import annotations
import csv
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from config import DATASET_DIR

CONTINUOUS_FPS = 5   # samples per second in continuous mode


# ---------- Feature extraction -----------------------------------------------

def _extract_features(hand: dict) -> list[float] | None:
    world_lm = hand.get("world_lm")
    if not world_lm or len(world_lm) < 21:
        return None

    wx, wy, wz = world_lm[0]
    centred = [[p[0] - wx, p[1] - wy, p[2] - wz] for p in world_lm]

    # Scale by wrist→middle-finger MCP (lm 9) distance.
    # MCP joints sit in the rigid palm so this is stable across all poses.
    lm9 = centred[9]
    scale = math.sqrt(lm9[0] ** 2 + lm9[1] ** 2 + lm9[2] ** 2)
    if scale < 1e-6:
        return None
    scaled = [[v / scale for v in pt] for pt in centred]

    # Normalise to canonical right-hand form.
    # MediaPipe's convention is inverted relative to the mirrored display:
    # "Right" == user's left hand as seen in the mirror.
    if hand.get("type") == "Right":
        scaled = [[-p[0], p[1], p[2]] for p in scaled]

    return [v for pt in scaled for v in pt]  # flatten → 63 floats


# ---------- Collector ---------------------------------------------------------

class TrainingCollector:

    def __init__(self):
        self.active_label: str | None = None
        self.is_continuous: bool = False

        self._session_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._samples: list[dict] = []          # {label, features, burst_id}
        self._session_files: dict[str, Path] = {}

        self._session_count: dict[str, int] = defaultdict(int)
        self._total_count:   dict[str, int] = {}

        self._next_burst_id     = 0
        self._current_burst_id: int | None = None
        self._last_op: tuple | None = None      # ("single"|"burst", label, ref)

        self._last_sample_t = 0.0
        self._interval      = 1.0 / CONTINUOUS_FPS

        # Continuous-mode buffer — flushed to disk on stop_continuous()
        self._burst_buffer: list[tuple[str, list[float], int]] = []
        self._burst_pending: bool = False       # True while buffer hasn't been written

    # ------------------------------------------------------------------
    def set_label(self, label: str):
        label = label.strip()
        if not label:
            return
        self.active_label = label
        total = self._count_all_sessions(label)
        self._total_count[label]   = total
        self._session_count[label] = sum(
            1 for s in self._samples if s["label"] == label
        )
        print(f"[COLLECTOR] Label → '{label}'  "
              f"(existing samples on disk: {total})")

    # ------------------------------------------------------------------
    def record_single(self, hand: dict | None) -> bool:
        """Record one sample from hand.  hand must be pre-resolved by the caller."""
        if not self.active_label:
            print("[COLLECTOR] No label set — press L while in training mode")
            return False
        if hand is None:
            return False
        feats = _extract_features(hand)
        if feats is None:
            return False

        idx = len(self._samples)
        self._append(self.active_label, feats, burst_id=None)
        self._last_op = ("single", self.active_label, idx)
        return True

    # ------------------------------------------------------------------
    def start_continuous(self):
        if self.is_continuous:
            return
        if not self.active_label:
            print("[COLLECTOR] No label set — press L while in training mode")
            return
        self.is_continuous     = True
        self._current_burst_id = self._next_burst_id
        self._next_burst_id   += 1
        self._last_op          = ("burst", self.active_label, self._current_burst_id)
        self._last_sample_t    = 0.0
        self._burst_buffer.clear()
        self._burst_pending    = True

    def stop_continuous(self):
        if not self.is_continuous:
            return
        self.is_continuous     = False
        self._current_burst_id = None
        self._burst_pending    = False

        # Flush buffered samples to disk in one batch write per label
        if self._burst_buffer:
            by_label: dict[str, list[list[float]]] = {}
            for label, feats, _ in self._burst_buffer:
                by_label.setdefault(label, []).append(feats)
            for label, rows in by_label.items():
                path = self._ensure_session_file(label)
                with open(path, "a", newline="") as f:
                    w = csv.writer(f)
                    for feats in rows:
                        w.writerow(f"{v:.6f}" for v in feats)
            self._burst_buffer.clear()

        info = self.get_overlay_info()
        print(f"[REC] Stopped.  '{self.active_label}' — "
              f"session: {info['session_count']}  total: {info['total_count']}")

    def tick(self, hand: dict | None):
        """Call every frame while is_continuous is True.  hand is the active hand."""
        if not self.is_continuous or not self.active_label:
            return
        now = time.monotonic()
        if now - self._last_sample_t < self._interval:
            return
        self._last_sample_t = now
        if hand is None:
            return
        feats = _extract_features(hand)
        if feats is None:
            return
        label = self.active_label
        bid   = self._current_burst_id
        # Buffer in memory; defer disk write to stop_continuous()
        self._burst_buffer.append((label, feats, bid))
        self._samples.append({"label": label, "features": feats, "burst_id": bid})
        self._session_count[label] = self._session_count.get(label, 0) + 1
        self._total_count[label]   = self._total_count.get(label, 0)   + 1

    # ------------------------------------------------------------------
    def delete_last(self) -> str:
        if self._last_op is None:
            return "nothing to undo"
        mode, label, ref = self._last_op

        if mode == "single":
            if (0 <= ref < len(self._samples)
                    and self._samples[ref]["label"] == label):
                self._samples.pop(ref)
                self._adjust_counts(label, -1)
                self._rewrite(label)
                self._last_op = None
                return f"removed 1 '{label}' sample"

        elif mode == "burst":
            before = len(self._samples)
            self._samples = [
                s for s in self._samples
                if not (s["label"] == label and s["burst_id"] == ref)
            ]
            n = before - len(self._samples)
            if n:
                self._adjust_counts(label, -n)
                if self._burst_pending:
                    # Burst not yet written to disk — discard buffer, stop recording
                    self._burst_buffer.clear()
                    if self.is_continuous:
                        self.is_continuous     = False
                        self._current_burst_id = None
                        self._burst_pending    = False
                else:
                    self._rewrite(label)
                self._last_op = None
                return f"removed {n} '{label}' sample(s) (burst)"

        return "nothing found to undo"

    # ------------------------------------------------------------------
    def get_overlay_info(self) -> dict:
        lbl = self.active_label
        return {
            "active_label"  : lbl,
            "session_count" : self._session_count.get(lbl, 0) if lbl else 0,
            "total_count"   : self._total_count.get(lbl, 0)   if lbl else 0,
            "is_recording"  : self.is_continuous,
        }

    # ------------------------------------------------------------------
    def _append(self, label: str, features: list[float], burst_id: int | None):
        """Write one sample to disk immediately (used for single-shot recording)."""
        path = self._ensure_session_file(label)
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(f"{v:.6f}" for v in features)
        self._samples.append({"label": label, "features": features,
                               "burst_id": burst_id})
        self._session_count[label] = self._session_count.get(label, 0) + 1
        self._total_count[label]   = self._total_count.get(label, 0)   + 1

    def _adjust_counts(self, label: str, delta: int):
        self._session_count[label] = max(
            0, self._session_count.get(label, 0) + delta)
        self._total_count[label]   = max(
            0, self._total_count.get(label, 0) + delta)

    def _ensure_session_file(self, label: str) -> Path:
        if label not in self._session_files:
            d = Path(DATASET_DIR) / label
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"session_{self._session_id}.csv"
            self._session_files[label] = p
        return self._session_files[label]

    def _rewrite(self, label: str):
        path = self._session_files.get(label)
        if path is None:
            return
        samples = [s for s in self._samples if s["label"] == label]
        if not samples:
            path.unlink(missing_ok=True)
            return
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            for s in samples:
                w.writerow(f"{v:.6f}" for v in s["features"])

    def _count_all_sessions(self, label: str) -> int:
        d = Path(DATASET_DIR) / label
        if not d.exists():
            return 0
        total = 0
        for f in d.glob("session_*.csv"):
            with open(f) as fp:
                total += sum(1 for ln in fp if ln.strip())
        return total
