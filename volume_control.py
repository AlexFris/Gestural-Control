"""
Windows system volume controller via pycaw.

Gracefully disabled when pycaw is not installed or not on Windows,
so the rest of the application runs unchanged on other platforms.

Usage:
    vc = VolumeController()
    if vc.available:
        vc.adjust(delta_degrees)   # positive = louder, negative = quieter
        print(vc.get_pct())        # current volume 0–100
"""

from __future__ import annotations

try:
    from pycaw.pycaw import AudioUtilities
    _PYCAW_OK = True
except Exception:
    _PYCAW_OK = False

from config import DIAL_VOLUME_SCALE


class VolumeController:
    """Wraps Windows IAudioEndpointVolume for dial-driven volume control."""

    def __init__(self):
        self._vol = None
        if not _PYCAW_OK:
            print("[VOLUME] pycaw not available — volume control disabled. "
                  "Install with: pip install pycaw comtypes")
            return
        try:
            devices   = AudioUtilities.GetSpeakers()
            self._vol = devices.EndpointVolume
            print(f"[VOLUME] System volume control ready  "
                  f"(current: {self.get_pct():.0f}%)")
        except Exception as e:
            print(f"[VOLUME] Could not initialise audio endpoint: {e}")

    @property
    def available(self) -> bool:
        return self._vol is not None

    def get_pct(self) -> float:
        """Return current master volume as 0–100."""
        return self._vol.GetMasterVolumeLevelScalar() * 100.0

    def set_pct(self, pct: float) -> None:
        """Set master volume to pct (0–100), clamped."""
        self._vol.SetMasterVolumeLevelScalar(
            max(0.0, min(1.0, pct / 100.0)), None)

    def adjust(self, delta_degrees: float) -> float:
        """
        Shift volume by delta_degrees / DIAL_VOLUME_SCALE.
        Returns the new volume percentage.
        """
        current = self._vol.GetMasterVolumeLevelScalar()
        new     = max(0.0, min(1.0, current + delta_degrees / DIAL_VOLUME_SCALE))
        self._vol.SetMasterVolumeLevelScalar(new, None)
        return new * 100.0
