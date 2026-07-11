"""
Rolling crowd analytics.

CrowdAnalytics consumes per-frame outputs (bottleneck cells, active tracks,
density map, flow grid) and maintains:

  * a bottleneck timeline (start/end/duration per congestion episode),
  * a turnaround log (tracks that resume movement after being stationary),
  * rolling time-series of count / mean-speed / density, and
  * derived insights (density trend, flow label, peak/low counts, etc.)
    over a configurable rolling window.

Thread-safe: intended to be shared between the camera processing thread
and the Flask/WebSocket request-handling threads.
"""

import collections
import math
import threading
import time
from typing import List

import numpy as np

from . import config


class CrowdAnalytics:
    """Aggregates per-frame pipeline output into rolling, dashboard-ready insights."""

    def __init__(self):
        self.bn_log: collections.deque = collections.deque(maxlen=config.BOTTLENECK_LOG_MAX)
        self.turnaround_log: collections.deque = collections.deque(maxlen=200)
        self.count_ts: collections.deque = collections.deque(maxlen=1200)
        self.speed_ts: collections.deque = collections.deque(maxlen=1200)
        self.density_ts: collections.deque = collections.deque(maxlen=1200)
        self._active_bottlenecks: dict = {}  # cell -> start_time
        self._lock = threading.Lock()

    def update(self, bottlenecks, tracks: List[dict], density, flow_grid) -> None:
        """Feed one frame's worth of pipeline output into the rolling logs."""
        now = time.time()
        with self._lock:
            self._update_bottleneck_timeline(bottlenecks, now)
            self._update_turnaround_log(tracks)
            self._update_time_series(tracks, density, now)

    def _update_bottleneck_timeline(self, bottlenecks, now: float) -> None:
        bn_set = set(map(tuple, bottlenecks))
        # Close out any bottleneck that has just ended.
        for cell in list(self._active_bottlenecks.keys()):
            if cell not in bn_set:
                duration = now - self._active_bottlenecks.pop(cell)
                self.bn_log.append({"cell": cell, "end": now, "duration": round(duration, 1)})
        # Start tracking any newly-flagged bottleneck.
        for cell in bn_set:
            if cell not in self._active_bottlenecks:
                self._active_bottlenecks[cell] = now

    def _update_turnaround_log(self, tracks: List[dict]) -> None:
        """A turnaround is a track resuming movement after being stationary >= 1s."""
        for t in tracks:
            resume_start = t.pop("_resume_stationary_start", None)
            resume_time = t.pop("_resume_time", None)
            if resume_start is not None and resume_time is not None:
                duration = resume_time - resume_start
                if duration >= 1.0:
                    self.turnaround_log.append(
                        {"id": t["id"], "duration": round(duration, 1), "time": resume_time}
                    )
                t["was_standing"] = False

    def _update_time_series(self, tracks: List[dict], density, now: float) -> None:
        speeds = [math.hypot(*t["velocity"]) for t in tracks]
        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        self.count_ts.append((now, len(tracks)))
        self.speed_ts.append((now, mean_speed))
        self.density_ts.append((now, float(np.mean(density))))

    def get_insights(self) -> dict:
        """Compute rolling-window insights: trend, flow label, peaks, bottleneck stats."""
        now = time.time()
        cutoff = now - config.ANALYTICS_WINDOW_SEC

        with self._lock:
            recent_density = [v for t, v in self.density_ts if t > cutoff]
            trend = self._density_trend(recent_density)

            recent_speed = [v for t, v in self.speed_ts if t > cutoff]
            mean_speed = round(float(np.mean(recent_speed)), 2) if recent_speed else 0.0

            recent_counts = [v for t, v in self.count_ts if t > cutoff]
            peak = max(recent_counts) if recent_counts else 0
            low = min(recent_counts) if recent_counts else 0

            recent_bottlenecks = [e for e in self.bn_log if e["end"] > cutoff]
            avg_bn_duration = (
                round(float(np.mean([e["duration"] for e in recent_bottlenecks])), 1)
                if recent_bottlenecks else 0.0
            )

            recent_turnarounds = [e for e in self.turnaround_log if e["time"] > cutoff]
            avg_turnaround = (
                round(float(np.mean([e["duration"] for e in recent_turnarounds])), 1)
                if recent_turnarounds else 0.0
            )

            flow_label = self._flow_label(mean_speed)

            return {
                "density_trend": trend,
                "mean_speed": mean_speed,
                "count_peak": peak,
                "count_low": low,
                "active_bns": len(self._active_bottlenecks),
                "bn_events": len(recent_bottlenecks),
                "avg_bn_duration": avg_bn_duration,
                "flow_label": flow_label,
                "turnaround_count": len(recent_turnarounds),
                "avg_turnaround": avg_turnaround,
            }

    @staticmethod
    def _density_trend(recent_density: List[float]) -> str:
        """Compare the first vs. second half of the rolling window to label a trend."""
        if len(recent_density) < 10:
            return "stable"
        half = len(recent_density) // 2
        rising = np.mean(recent_density[half:]) > np.mean(recent_density[:half])
        return "rising" if rising else "falling"

    @staticmethod
    def _flow_label(mean_speed: float) -> str:
        if mean_speed > config.SPEED_SLOW:
            return "flowing"
        if mean_speed > config.SPEED_STANDING:
            return "slow"
        return "stagnant"

    def max_stationary_duration(self, tracks: List[dict]) -> float:
        """Longest current stationary streak among active tracks, in seconds."""
        now = time.time()
        durations = [
            now - t["stationary_start"] for t in tracks if t["stationary_start"] is not None
        ]
        return round(max(durations, default=0.0), 1)

    def get_temporal_series(self, last_n_sec: int = 120) -> list:
        """Recent (relative_time, count, speed) points for the dashboard's mini-chart."""
        now = time.time()
        cutoff = now - last_n_sec
        with self._lock:
            count_points = [(t, v) for t, v in self.count_ts if t > cutoff]
            speed_by_time = {t: v for t, v in self.speed_ts if t > cutoff}
        return [
            {"t": round(t - now, 1), "count": int(v), "speed": round(speed_by_time.get(t, 0.0), 2)}
            for t, v in count_points
        ]

    def get_recent_turnarounds(self, n: int = 8) -> list:
        with self._lock:
            return list(self.turnaround_log)[-n:]
