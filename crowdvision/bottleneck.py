"""
Grid-level flow analysis and dual-mode bottleneck detection.

Two independent detection strategies are supported, togglable at runtime:

  * "current"   — a cell is flagged when it is both dense (top density
                  fraction of the frame) and slow (mean track speed below
                  a threshold): a live congestion zone.
  * "predicted" — a cell is flagged when several neighbouring cells have
                  velocity vectors converging into it: anticipated
                  congestion, 2-3 seconds ahead of it forming.

A decayed per-cell persistence score is also maintained so that
frequently-congested zones can be distinguished from one-off spikes.
"""

import math
from typing import List, Tuple

import numpy as np

from . import config

Cell = Tuple[int, int]


def compute_flow_per_region(
    tracks: list, height: int, width: int
) -> Tuple[list, np.ndarray]:
    """
    Bucket active tracks into grid cells and compute each cell's mean
    velocity, track count, and mean speed.

    Returns:
        (cells, flow_grid) where flow_grid[r, c] = (vx, vy, track_count, mean_speed).
    """
    rows, cols = config.GRID_ROWS, config.GRID_COLS
    cell_h, cell_w = height // rows, width // cols

    cells = [[[] for _ in range(cols)] for _ in range(rows)]
    for t in tracks:
        vx, vy = t["velocity"]
        cx, cy = t["history"][-1]
        r = min(int(cy // cell_h), rows - 1)
        c = min(int(cx // cell_w), cols - 1)
        cells[r][c].append((t["id"], vx, vy))

    flow_grid = np.zeros((rows, cols, 4))
    for r in range(rows):
        for c in range(cols):
            entries = cells[r][c]
            if entries:
                flow_grid[r, c, 0] = np.mean([v[1] for v in entries])
                flow_grid[r, c, 1] = np.mean([v[2] for v in entries])
                flow_grid[r, c, 2] = len(entries)
                flow_grid[r, c, 3] = np.mean([math.hypot(v[1], v[2]) for v in entries])

    return cells, flow_grid


def detect_current_bottlenecks(
    flow_grid: np.ndarray, density: np.ndarray, height: int, width: int
) -> List[Cell]:
    """
    "Current" mode: flag cells that are both dense and slow-moving right now.
    """
    rows, cols = config.GRID_ROWS, config.GRID_COLS
    cell_h, cell_w = height // rows, width // cols
    max_density = max(float(np.max(density)), 1e-6)

    bottlenecks = []
    for r in range(rows):
        for c in range(cols):
            _vx, _vy, track_count, mean_speed = flow_grid[r, c]

            # Gate on the *current* live track count — an empty cell can never
            # be a bottleneck. Without this gate, the temporally-smoothed
            # density map keeps a cell looking "dense" for a while after
            # people have actually left it, and mean_speed == 0 on an empty
            # cell always satisfies the speed threshold — producing
            # persistent false positives on cells nobody is standing in.
            if track_count < 1:
                continue

            cell_density = float(
                np.sum(density[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w])
            )
            is_dense = cell_density / max_density > config.BOTTLENECK_DENSITY_PCT
            is_slow = mean_speed < config.BOTTLENECK_SPEED_MAX
            if is_dense and is_slow:
                bottlenecks.append((r, c))

    return bottlenecks


def detect_predicted_bottlenecks(flow_grid: np.ndarray) -> List[Cell]:
    """
    "Predicted" mode: flag cells where >=2 of the 4 orthogonal neighbours
    have velocity vectors converging into it (anticipated congestion).
    """
    rows, cols = config.GRID_ROWS, config.GRID_COLS
    bottlenecks = []

    for r in range(rows):
        for c in range(cols):
            inflow_count = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                nvx, nvy, ncount, _ = flow_grid[nr, nc]
                if ncount < 1:
                    continue
                # Direction from neighbour to this cell.
                dx, dy = c - nc, r - nr
                cos_sim = (nvx * dx + nvy * dy) / (
                    math.hypot(nvx, nvy) * math.hypot(dx, dy) + 1e-6
                )
                if cos_sim > config.CONVERGENCE_THRESHOLD:
                    inflow_count += 1
            if inflow_count >= 2:
                bottlenecks.append((r, c))

    return bottlenecks


class BottleneckScoreTracker:
    """Maintains a decayed per-cell persistence score across frames."""

    def __init__(self, rows: int = config.GRID_ROWS, cols: int = config.GRID_COLS):
        self.scores = np.zeros((rows, cols), dtype=np.float32)

    def update(self, bottlenecks: List[Cell]) -> None:
        """score[r][c] = decay * score[r][c] + (1 if currently flagged else 0)."""
        self.scores *= config.BN_SCORE_DECAY
        for r, c in bottlenecks:
            self.scores[r, c] += 1.0

    def normalized_flat(self) -> List[float]:
        """Flattened, row-major scores normalised to [0, 1] for the dashboard."""
        peak = float(self.scores.max()) if self.scores.max() > 0 else 1.0
        rows, cols = self.scores.shape
        return [
            round(float(self.scores[r, c] / peak), 3)
            for r in range(rows)
            for c in range(cols)
        ]
