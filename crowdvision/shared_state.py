"""
Thread-safe shared state between the camera-processing thread and the
Flask/WebSocket request-handling threads.

The camera thread is the sole writer (via `publish`); the web layer is the
sole reader (via `snapshot`), plus a small runtime control surface (bottleneck
mode / heatmap view) that the dashboard can toggle via HTTP.
"""

import threading
from typing import Tuple


class SharedState:
    """Holds the latest rendered frame, latest stats, and runtime toggles."""

    def __init__(self, default_bn_mode: str = "current", default_hm_view: str = "frame"):
        self._lock = threading.Lock()
        self._latest_frame_b64: str = ""
        self._latest_stats: dict = {}
        self._control = {"bn_mode": default_bn_mode, "hm_view": default_hm_view}

    def publish(self, frame_b64: str, stats: dict) -> None:
        """Called by the camera thread once per processed frame."""
        with self._lock:
            self._latest_frame_b64 = frame_b64
            self._latest_stats = {**stats, "hm_view": self._control["hm_view"]}

    def snapshot(self) -> Tuple[str, dict]:
        """Called by the WebSocket handler to fetch the latest published frame + stats."""
        with self._lock:
            return self._latest_frame_b64, dict(self._latest_stats)

    def set_control(self, key: str, value: str) -> None:
        with self._lock:
            self._control[key] = value

    def get_control(self, key: str) -> str:
        with self._lock:
            return self._control[key]

    def control_snapshot(self) -> dict:
        with self._lock:
            return dict(self._control)
