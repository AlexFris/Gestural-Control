"""
Unified camera abstraction.

Returns frames as:
    color   : np.ndarray  BGR uint8, always present
    depth   : np.ndarray | None  uint16 mm, Kinect only
    ir      : np.ndarray | None  uint16, Kinect only

Usage:
    with CameraSource() as cam:
        for color, depth, ir in cam.frames():
            ...
"""

from __future__ import annotations
import time
import cv2
import numpy as np
from typing import Iterator, Tuple, Optional

from config import CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT

FrameTuple = Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def _try_import_kinect():
    try:
        from kinect_sensor import KinectSensor
        return KinectSensor
    except Exception as e:
        print(f"[Camera] Kinect import failed: {e}")
        return None


class CameraSource:
    """
    Opens Kinect v2 if available, otherwise falls back to the webcam at
    CAMERA_DEVICE.  The public interface is identical in both cases.
    """

    def __init__(self, force_webcam: bool = False):
        self._kinect = None
        self._cap = None
        self._use_kinect = False

        KinectSensor = None if force_webcam else _try_import_kinect()

        if KinectSensor is not None:
            try:
                self._kinect = KinectSensor(
                    enable_color=True,
                    enable_depth=False,
                    enable_infrared=False,
                )
                self._use_kinect = True
                print("[Camera] Kinect v2 initialised (color only)")
                return
            except Exception as e:
                print(f"[Camera] Kinect init failed ({e}), falling back to webcam")

        self._cap = cv2.VideoCapture(CAMERA_DEVICE)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {CAMERA_DEVICE}")
        print(f"[Camera] Webcam {CAMERA_DEVICE} opened ({CAMERA_WIDTH}x{CAMERA_HEIGHT})")

    # ------------------------------------------------------------------
    def read(self) -> Optional[FrameTuple]:
        """Return (color, depth, ir) or None on failure."""
        if self._use_kinect:
            return self._read_kinect()
        return self._read_webcam()

    def frames(self) -> Iterator[FrameTuple]:
        """Yield frames continuously until failure."""
        _no_frame_since: float | None = None
        _KINECT_WARMUP_SECS = 8.0   # wait up to this long for the first frame

        while True:
            result = self.read()

            if result is None:
                if not self._use_kinect:
                    break   # webcam capture failed — exit

                # Kinect not ready yet — keep polling up to the warmup limit
                now = time.monotonic()
                if _no_frame_since is None:
                    _no_frame_since = now
                elif now - _no_frame_since > _KINECT_WARMUP_SECS:
                    print("[Camera] Kinect produced no frames — exiting")
                    break
                continue

            _no_frame_since = None
            yield result

    @property
    def source_name(self) -> str:
        return "Kinect v2" if self._use_kinect else f"Webcam {CAMERA_DEVICE}"

    # ------------------------------------------------------------------
    def _read_webcam(self) -> Optional[FrameTuple]:
        ok, frame = self._cap.read()
        if not ok:
            return None
        frame = cv2.flip(frame, 1)  # mirror so left/right feel natural
        return frame, None, None

    def _read_kinect(self) -> Optional[FrameTuple]:
        try:
            fs = self._kinect.poll_frames()
        except Exception as e:
            print(f"[Camera] Kinect frame error: {e} — stopping")
            return None
        if fs.color is None:
            return None
        color = cv2.flip(fs.color, 1)
        # Resize from native 1920×1080 down to the configured camera resolution.
        # This reduces downstream memory pressure and improves pipeline stability
        # on bandwidth-constrained USB connections.
        if color.shape[1] != CAMERA_WIDTH or color.shape[0] != CAMERA_HEIGHT:
            color = cv2.resize(color, (CAMERA_WIDTH, CAMERA_HEIGHT),
                               interpolation=cv2.INTER_LINEAR)
        depth = np.fliplr(fs.depth)    if fs.depth    is not None else None
        ir    = np.fliplr(fs.infrared) if fs.infrared is not None else None
        return color, depth, ir

    # ------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._cap is not None:
            self._cap.release()
        if self._kinect is not None:
            self._kinect.close()
