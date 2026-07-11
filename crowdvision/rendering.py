"""
Visual rendering helpers.

Two kinds of visual output are produced each frame:

  1. The annotated main video feed — bounding boxes, trajectory trails,
     velocity arrows, grid lines, and bottleneck highlights, drawn onto
     a copy of the raw frame with OpenCV.
  2. Small heatmap thumbnails (JET for the current frame, HOT for the
     cumulative view) encoded as base64 JPEG for the dashboard sidebar.
"""

import base64
import math
from typing import Tuple

import cv2
import numpy as np

from . import config
from .tracking import classify_movement

# Colour used per movement classification, in BGR (OpenCV convention).
MOVEMENT_COLOR = {
    "moving": (0, 220, 100),
    "slow": (0, 160, 255),
    "standing": (60, 60, 255),
}


def _draw_arrow(
    img: np.ndarray,
    cx: int,
    cy: int,
    vx: float,
    vy: float,
    color: Tuple[int, int, int],
    scale: float = 5.0,
    min_len: float = 6,
) -> None:
    """Draw a velocity arrow from (cx, cy), skipping ones too short to be meaningful."""
    ex, ey = int(cx + vx * scale), int(cy + vy * scale)
    if math.hypot(ex - cx, ey - cy) < min_len:
        return
    cv2.arrowedLine(img, (cx, cy), (ex, ey), color, 2, tipLength=0.35, line_type=cv2.LINE_AA)


def encode_heatmap_thumbnail(
    density: np.ndarray,
    colormap: int,
    size: Tuple[int, int] = (160, 100),
    threshold: float = 0.02,
) -> str:
    """
    Render a density map as a small colour-mapped thumbnail on a black
    background (values below `threshold` of the peak are masked out),
    encoded as a base64 JPEG string for embedding in the WebSocket payload.
    """
    peak = float(density.max())
    if peak < 1e-6:
        blank = np.zeros((size[1], size[0], 3), np.uint8)
        _, buf = cv2.imencode(".jpg", blank)
        return base64.b64encode(buf).decode()

    normalized = np.clip(density / peak * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, colormap)
    mask = cv2.GaussianBlur((density > peak * threshold).astype(np.float32), (11, 11), 4)
    mask = mask[:, :, np.newaxis]
    masked = np.clip(colored.astype(np.float32) * mask, 0, 255).astype(np.uint8)

    thumbnail = cv2.resize(masked, size)
    _, buf = cv2.imencode(".jpg", thumbnail, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return base64.b64encode(buf).decode()


def render_frame(
    frame: np.ndarray,
    tracks: list,
    global_count: int,
    fps: float,
    flow_grid: np.ndarray,
    bottlenecks: list,
    bn_mode: str,
) -> np.ndarray:
    """
    Draw the full annotated video overlay: per-track boxes/trails/arrows,
    the spatial grid, bottleneck highlights, and a HUD strip.

    Note: this is the clean video feed — it does NOT include the heatmap
    overlay (that is rendered separately as its own thumbnail).
    """
    h, w = frame.shape[:2]
    rows, cols = config.GRID_ROWS, config.GRID_COLS
    cell_h, cell_w = h // rows, w // cols
    out = frame.copy()

    _draw_tracks(out, tracks)
    _draw_grid_lines(out, h, w, rows, cols, cell_h, cell_w)
    _draw_flow_arrows(out, flow_grid, rows, cols, cell_h, cell_w)
    _draw_bottlenecks(out, bottlenecks, bn_mode, cell_h, cell_w)
    _draw_hud(out, tracks, global_count, fps, bottlenecks, bn_mode, w)

    return out


def _draw_tracks(out: np.ndarray, tracks: list) -> None:
    for t in tracks:
        movement = classify_movement(t)
        color = MOVEMENT_COLOR[movement]

        # Fading trajectory trail.
        points = list(t["history"])
        for i in range(1, len(points)):
            fade = i / len(points)
            faded_color = tuple(int(v * fade) for v in color)
            cv2.line(out, points[i - 1], points[i], faded_color, 1, cv2.LINE_AA)

        x1, y1, x2, y2 = t["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            out, f"{t['id']}{movement[0].upper()}", (x1, y1 - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA,
        )

        if movement != "standing":
            vx, vy = t["velocity"]
            _draw_arrow(out, (x1 + x2) // 2, (y1 + y2) // 2, vx, vy, color, scale=4.0, min_len=5)


def _draw_grid_lines(out, h, w, rows, cols, cell_h, cell_w) -> None:
    for r in range(rows):
        cv2.line(out, (0, r * cell_h), (w, r * cell_h), (255, 255, 255), 1)
    for c in range(cols):
        cv2.line(out, (c * cell_w, 0), (c * cell_w, h), (255, 255, 255), 1)


def _draw_flow_arrows(out, flow_grid, rows, cols, cell_h, cell_w) -> None:
    for r in range(rows):
        for c in range(cols):
            vx, vy, count, mean_speed = flow_grid[r, c]
            if count < config.REGION_FLOW_MIN_TRACKS:
                continue
            ratio = min(mean_speed / 8.0, 1.0)
            arrow_color = (0, int(200 * (1 - ratio) + 255 * ratio), int(255 * (1 - ratio)))
            _draw_arrow(
                out, c * cell_w + cell_w // 2, r * cell_h + cell_h // 2, vx, vy, arrow_color, scale=6.0
            )


def _draw_bottlenecks(out, bottlenecks, bn_mode, cell_h, cell_w) -> None:
    for (r, c) in bottlenecks:
        overlay = out.copy()
        highlight_color = (0, 0, 180) if bn_mode == "current" else (180, 0, 180)
        cv2.rectangle(
            overlay, (c * cell_w, r * cell_h), ((c + 1) * cell_w, (r + 1) * cell_h),
            highlight_color, -1,
        )
        out[:] = cv2.addWeighted(overlay, 0.28, out, 0.72, 0)
        label = "CURR" if bn_mode == "current" else "PRED"
        cv2.putText(
            out, label, (c * cell_w + 3, r * cell_h + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 130, 255), 1, cv2.LINE_AA,
        )


def _draw_hud(out, tracks, global_count, fps, bottlenecks, bn_mode, w) -> None:
    hud = out.copy()
    cv2.rectangle(hud, (0, 0), (w, 44), (6, 8, 12), -1)
    out[:] = cv2.addWeighted(hud, 0.70, out, 0.30, 0)

    cv2.putText(out, f"COUNT:{global_count}", (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 230, 255), 2, cv2.LINE_AA)

    standing_count = sum(1 for t in tracks if classify_movement(t) == "standing")
    cv2.putText(out, f"STAND:{standing_count}", (w // 2 - 80, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 255), 1, cv2.LINE_AA)

    cv2.putText(out, f"BN[{bn_mode[0].upper()}]:{len(bottlenecks)}", (w // 2 + 30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 140, 0), 1, cv2.LINE_AA)

    cv2.putText(out, f"{fps:.1f}fps", (w - 85, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 130, 130), 1, cv2.LINE_AA)
