"""
Frame-processing pipeline: ties detection, density mapping, tracking,
bottleneck detection, analytics, and rendering together into a single
`process_frame` call per video frame.

This module has no Flask/threading knowledge — it's a pure function of
(frame, model, mutable pipeline state) -> (annotated_frame, stats_dict),
which keeps it easy to test or reuse outside the web server.
"""

import time
from typing import Tuple

import numpy as np

from . import config
from .analytics import CrowdAnalytics
from .bottleneck import (
    BottleneckScoreTracker,
    compute_flow_per_region,
    detect_current_bottlenecks,
    detect_predicted_bottlenecks,
)
from .density import DensityMapper, grid_counts
from .rendering import encode_heatmap_thumbnail, render_frame
from .tracking import SimpleByteTracker, classify_movement

import cv2


class CrowdVisionPipeline:
    """
    Holds all per-run mutable state (tracker, density buffers, analytics,
    bottleneck score) and exposes a single `process_frame` entry point.
    """

    def __init__(self):
        self.tracker = SimpleByteTracker()
        self.density_mapper = DensityMapper()
        self.bottleneck_scores = BottleneckScoreTracker()
        self.analytics = CrowdAnalytics()
        self._prev_time = time.time()
        self._fps_smooth = float(config.TARGET_FPS)

    def process_frame(self, frame: np.ndarray, model, bn_mode: str) -> Tuple[np.ndarray, dict]:
        """
        Run one frame through the full pipeline.

        Args:
            frame: raw BGR frame from the video source.
            model: a loaded Ultralytics YOLO model.
            bn_mode: "current" or "predicted" — which bottleneck strategy to use.

        Returns:
            (annotated_frame, stats) — stats is a JSON-serialisable dict
            matching the payload the dashboard expects over WebSocket.
        """
        h, w = frame.shape[:2]

        detections = self._detect_people(frame, model)

        raw_density = self.density_mapper.build_density_map(detections, h, w)
        smoothed_density, cumulative_density = self.density_mapper.update(raw_density)

        active_tracks = self.tracker.update(detections)
        _, flow_grid = compute_flow_per_region(active_tracks, h, w)

        bottlenecks = self._detect_bottlenecks(bn_mode, flow_grid, smoothed_density, h, w)
        self.bottleneck_scores.update(bottlenecks)

        self.analytics.update(bottlenecks, active_tracks, smoothed_density, flow_grid)
        insights = self.analytics.get_insights()
        max_stationary = self.analytics.max_stationary_duration(active_tracks)
        temporal_series = self.analytics.get_temporal_series(last_n_sec=120)
        recent_turnarounds = self.analytics.get_recent_turnarounds(8)

        movement_counts = self._count_movement_states(active_tracks)
        grid_flat = [round(v) for v in grid_counts(smoothed_density)]

        fps = self._update_fps()

        annotated = render_frame(
            frame, active_tracks, len(detections), fps, flow_grid, bottlenecks, bn_mode
        )

        frame_heatmap = encode_heatmap_thumbnail(smoothed_density, cv2.COLORMAP_JET)
        cumulative_heatmap = encode_heatmap_thumbnail(cumulative_density, cv2.COLORMAP_HOT)

        stats = {
            "count": len(detections),
            "fps": round(fps, 1),
            "grid": grid_flat,
            "bottlenecks": bottlenecks,
            "bn_mode": bn_mode,
            "bn_score": self.bottleneck_scores.normalized_flat(),
            "active_tracks": len(active_tracks),
            "mov_moving": movement_counts["moving"],
            "mov_slow": movement_counts["slow"],
            "mov_standing": movement_counts["standing"],
            "insights": insights,
            "max_stationary": max_stationary,
            "temporal": temporal_series,
            "turnarounds": recent_turnarounds,
            "frame_heatmap": frame_heatmap,
            "cum_heatmap": cumulative_heatmap,
        }
        return annotated, stats

    @staticmethod
    def _detect_people(frame, model) -> list:
        """Run YOLO person detection, returning (x1, y1, x2, y2, confidence) tuples."""
        results = model(frame, classes=[0], conf=config.CONF_THRESHOLD, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append((x1, y1, x2, y2, float(box.conf[0])))
        return detections

    @staticmethod
    def _detect_bottlenecks(bn_mode, flow_grid, smoothed_density, h, w) -> list:
        if bn_mode == "current":
            return detect_current_bottlenecks(flow_grid, smoothed_density, h, w)
        return detect_predicted_bottlenecks(flow_grid)

    @staticmethod
    def _count_movement_states(tracks) -> dict:
        counts = {"moving": 0, "slow": 0, "standing": 0}
        for t in tracks:
            counts[classify_movement(t)] += 1
        return counts

    def _update_fps(self) -> float:
        now = time.time()
        elapsed = now - self._prev_time
        self._prev_time = now
        instantaneous = 1.0 / elapsed if elapsed > 0 else config.TARGET_FPS
        self._fps_smooth = 0.85 * self._fps_smooth + 0.15 * instantaneous
        return self._fps_smooth
