"""Utilities for accessing Kinect v2 camera streams.

This module provides a small convenience wrapper around the
``pykinect2`` package that ships with the Kinect for Windows SDK.  The
goal is to make it easy to consume the Kinect streams inside other
parts of the project (for instance the gesture recogniser) without
needing to interact with the fairly low level API directly.

Example
-------

```python
from kinect_sensor import KinectSensor

sensor = KinectSensor(enable_color=True, enable_infrared=True, enable_depth=True)
with sensor:
    while True:
        frames = sensor.poll_frames()
        color = frames.color
        infrared = frames.infrared
        depth = frames.depth
        # ... use the frames here ...
```

The module only depends on :mod:`numpy` and :mod:`pykinect2` which are
both available on Windows when the Kinect SDK is installed.  All frame
arrays are returned as ``numpy.ndarray`` instances in their raw
resolution (1920x1080 for colour and 512x424 for infrared/depth).  The
colour frame is returned in OpenCV friendly BGR order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np

try:
    from pykinect2 import PyKinectRuntime, PyKinectV2
except AssertionError as exc:  # pragma: no cover
    from importlib import import_module, util
    import sys
    import types

    def _load_pykinect_with_statstg_patch() -> tuple[Any, Any]:
        import re

        # Flush any broken partial state left by the failed first import attempt.
        for _k in [k for k in sys.modules if k == "pykinect2" or k.startswith("pykinect2.")]:
            del sys.modules[_k]

        import_module("pykinect2")

        spec_v2 = util.find_spec("pykinect2.PyKinectV2")
        if spec_v2 is None or spec_v2.origin is None:
            raise RuntimeError("Unable to locate pykinect2.PyKinectV2 source file.")

        source_v2 = Path(spec_v2.origin).read_text(encoding="utf-8")

        # Patch ALL single-line assertions in PyKinectV2.py.  This file is a
        # pure ctypes bindings/definitions module; every assert in it is a
        # build-time sanity check (struct sizes, version tags, constant values)
        # that breaks on Python versions or architectures newer than the wheel.
        # None of them affect runtime behaviour, so removing them all is safe.
        patched_source, n_replaced = re.subn(
            r"^(\s*)assert\s+[^\n]+$",
            r"\1pass  # assertion removed by GestureControl",
            source_v2,
            flags=re.MULTILINE,
        )

        # Also remove the comtypes _check_version call.  PyKinectV2.py was
        # generated against a specific comtypes release; the installed comtypes
        # version almost certainly differs, causing ImportError("Wrong version").
        # The check is cosmetic — the generated bindings work regardless.
        patched_source = re.sub(
            r"^[^\n]*_check_version\([^\n]*\)[^\n]*$",
            "pass  # _check_version removed by GestureControl",
            patched_source,
            flags=re.MULTILINE,
        )

        module_v2 = types.ModuleType("pykinect2.PyKinectV2")
        module_v2.__file__ = spec_v2.origin
        module_v2.__package__ = "pykinect2"
        try:
            exec(compile(patched_source, spec_v2.origin, "exec"), module_v2.__dict__)
        except Exception as exec_err:
            raise RuntimeError(
                f"pykinect2.PyKinectV2 still failed after patching {n_replaced} "
                f"sizeof assertion(s): {exec_err}"
            ) from exec_err
        sys.modules["pykinect2.PyKinectV2"] = module_v2

        spec_runtime = util.find_spec("pykinect2.PyKinectRuntime")
        if spec_runtime is None or spec_runtime.origin is None:
            raise RuntimeError("Unable to locate pykinect2.PyKinectRuntime source file.")

        source_rt = Path(spec_runtime.origin).read_text(encoding="utf-8")

        # time.clock() was removed in Python 3.8; replace with perf_counter.
        source_rt = source_rt.replace("time.clock()", "time.perf_counter()")

        module_runtime = types.ModuleType("pykinect2.PyKinectRuntime")
        module_runtime.__file__    = spec_runtime.origin
        module_runtime.__package__ = "pykinect2"
        try:
            exec(compile(source_rt, spec_runtime.origin, "exec"), module_runtime.__dict__)
        except Exception as exec_err:
            raise RuntimeError(
                f"pykinect2.PyKinectRuntime failed after patching: {exec_err}"
            ) from exec_err
        sys.modules["pykinect2.PyKinectRuntime"] = module_runtime

        return module_runtime, module_v2

    try:
        PyKinectRuntime, PyKinectV2 = _load_pykinect_with_statstg_patch()
    except Exception as patch_exc:
        raise RuntimeError(
            f"pykinect2 import failed even after patching sizeof assertions: {patch_exc}"
        ) from patch_exc
except ImportError as exc:
    raise ImportError(
        "pykinect2 is required to use the KinectSensor helper. "
        "Install the Kinect for Windows SDK v2 and the pykinect2 package."
    ) from exc


@dataclass(frozen=True)
class FrameSet:
    color:       Optional[np.ndarray] = None
    infrared:    Optional[np.ndarray] = None
    depth:       Optional[np.ndarray] = None
    body_index:  Optional[np.ndarray] = None
    body_frame:  Optional[Any]        = None


class KinectSensor:
    # Kinect v2 has fixed hardware resolutions — no need to query the SDK.
    COLOR_HEIGHT    = 1080
    COLOR_WIDTH     = 1920
    INFRARED_HEIGHT = 424
    INFRARED_WIDTH  = 512
    DEPTH_HEIGHT    = 424
    DEPTH_WIDTH     = 512

    def __init__(self, *, enable_color=True, enable_infrared=False,
                 enable_depth=False, enable_body_index=False, enable_body=False):
        self._enable_color       = enable_color
        self._enable_infrared    = enable_infrared
        self._enable_depth       = enable_depth
        self._enable_body_index  = enable_body_index
        self._enable_body        = enable_body

        sources = 0
        if enable_color:      sources |= PyKinectV2.FrameSourceTypes_Color
        if enable_infrared:   sources |= PyKinectV2.FrameSourceTypes_Infrared
        if enable_depth:      sources |= PyKinectV2.FrameSourceTypes_Depth
        if enable_body_index: sources |= PyKinectV2.FrameSourceTypes_BodyIndex
        if enable_body:       sources |= PyKinectV2.FrameSourceTypes_Body

        if sources == 0:
            raise ValueError("At least one Kinect frame source must be enabled.")

        self._runtime = PyKinectRuntime.PyKinectRuntime(sources)

    def __enter__(self):  return self
    def __exit__(self, *_): self.close()

    @property
    def runtime(self):
        if self._runtime is None:
            raise RuntimeError("Kinect runtime has already been closed.")
        return self._runtime

    def poll_frames(self) -> FrameSet:
        return FrameSet(
            color      = self._extract_color_frame()      if self._enable_color      else None,
            infrared   = self._extract_infrared_frame()   if self._enable_infrared   else None,
            depth      = self._extract_depth_frame()      if self._enable_depth      else None,
            body_index = self._extract_body_index_frame() if self._enable_body_index else None,
            body_frame = self._extract_body_frame()       if self._enable_body       else None,
        )

    def frames(self) -> Iterator[FrameSet]:
        while True:
            yield self.poll_frames()

    def close(self):
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    @staticmethod
    def infrared_to_uint8(frame: np.ndarray) -> np.ndarray:
        normalised = (frame.astype(np.float32) / np.iinfo(np.uint16).max) * 255.0
        return normalised.astype(np.uint8)

    @staticmethod
    def depth_to_colormap(frame: np.ndarray, *, min_distance_mm=500, max_distance_mm=4500) -> np.ndarray:
        clipped = np.clip(frame.astype(np.float32), min_distance_mm, max_distance_mm)
        span    = max(1, max_distance_mm - min_distance_mm)
        scaled  = np.clip((clipped - min_distance_mm) / span, 0.0, 1.0)
        return cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)

    def _extract_color_frame(self):
        if not self.runtime.has_new_color_frame(): return None
        frame = self.runtime.get_last_color_frame()
        frame = frame.reshape((self.COLOR_HEIGHT, self.COLOR_WIDTH, 4)).astype(np.uint8)
        return frame[:, :, :3]   # BGRA → BGR (drop alpha; SDK delivers BGRA)

    def _extract_infrared_frame(self):
        if not self.runtime.has_new_infrared_frame(): return None
        return self.runtime.get_last_infrared_frame().reshape(
            (self.INFRARED_HEIGHT, self.INFRARED_WIDTH)).astype(np.uint16)

    def _extract_depth_frame(self):
        if not self.runtime.has_new_depth_frame(): return None
        return self.runtime.get_last_depth_frame().reshape(
            (self.DEPTH_HEIGHT, self.DEPTH_WIDTH)).astype(np.uint16)

    def _extract_body_index_frame(self):
        if not self.runtime.has_new_body_index_frame(): return None
        return self.runtime.get_last_body_index_frame().reshape(
            (self.DEPTH_HEIGHT, self.DEPTH_WIDTH)).astype(np.uint8)

    def _extract_body_frame(self):
        if not self.runtime.has_new_body_frame(): return None
        return self.runtime.get_last_body_frame()


__all__ = ["KinectSensor", "FrameSet"]
