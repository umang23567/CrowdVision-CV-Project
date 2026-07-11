"""
Density mapping.

Converts raw person detections into a smooth, whole-frame density surface
(a simple KDE built from unit impulses + a single global Gaussian blur),
then maintains two rolling views of that surface:

  * a short-term temporally-smoothed map (last N frames averaged), and
  * a long-term cumulative map (EMA), giving a persistent "heat" memory.

Also provides the N x M region-grid aggregation used for zone-level counts.
"""

import collections
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from . import config


class DensityMapper:
    """Stateful density-map builder (holds the temporal buffer + EMA memory)."""

    def __init__(
        self,
        temporal_window: int = config.TEMPORAL_WINDOW,
        ema_alpha: float = 0.05,
    ):
        self._frame_buffer: collections.deque = collections.deque(maxlen=temporal_window)
        self._cumulative: Optional[np.ndarray] = None
        self._ema_alpha = ema_alpha

    @staticmethod
    def build_density_map(
        detections: Sequence[Tuple], height: int, width: int
    ) -> np.ndarray:
        """
        Build a true whole-frame density map (KDE-style):
        place a unit impulse at each detection centroid, then apply a
        single global Gaussian blur sized relative to the frame.

        Accepts either (x1, y1, x2, y2, ...) boxes or bare (x, y) points.
        """
        density = np.zeros((height, width), dtype=np.float32)
        if not detections:
            return density

        for det in detections:
            if len(det) >= 4:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            else:
                cx, cy = int(det[0]), int(det[1])
            density[np.clip(cy, 0, height - 1), np.clip(cx, 0, width - 1)] += 1.0

        # Perspective-aware sigma: scales with frame size, floored at 15px.
        sigma = max(min(height, width) * 0.08, 15.0)
        ksize = max(int(6 * sigma) | 1, 31)  # odd kernel size
        return cv2.GaussianBlur(density, (ksize, ksize), sigma)

    def update(self, density: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Feed a new frame's raw density map into the rolling buffers.

        Returns:
            (smoothed_frame_density, cumulative_density) — both copies,
            safe for the caller to hold onto or mutate.
        """
        self._frame_buffer.append(density)
        smoothed = np.mean(self._frame_buffer, axis=0)

        if self._cumulative is None or self._cumulative.shape != density.shape:
            self._cumulative = density.copy()
        else:
            alpha = self._ema_alpha
            self._cumulative = (1.0 - alpha) * self._cumulative + alpha * density

        return smoothed, self._cumulative.copy()


def grid_counts(
    density: np.ndarray,
    rows: int = config.GRID_ROWS,
    cols: int = config.GRID_COLS,
) -> list:
    """Sum the density map within each grid cell, returned as a flat row-major list."""
    h, w = density.shape
    cell_h, cell_w = h // rows, w // cols
    return [
        float(np.sum(density[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]))
        for r in range(rows)
        for c in range(cols)
    ]
