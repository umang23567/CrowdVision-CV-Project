"""
Central configuration for CrowdVision.

All tunable constants live here so that behaviour can be adjusted without
touching pipeline logic. Values are unchanged from the original prototype —
this module only gives them names, groupings, and documentation.
"""

# ─────────────────────────────────────────────────────────────────────────
# Video source & model
# ─────────────────────────────────────────────────────────────────────────
SOURCE = "6387-191695740.mp4"      # Video file path or webcam index (e.g. 0)
MODEL_NAME = "yolo26l.pt"          # Ultralytics YOLO weights (person class used)
CONF_THRESHOLD = 0.35              # Minimum detection confidence to keep a box

# ─────────────────────────────────────────────────────────────────────────
# Spatial grid (used for density counts, flow analysis, bottleneck detection)
# ─────────────────────────────────────────────────────────────────────────
GRID_ROWS = 6
GRID_COLS = 8

# ─────────────────────────────────────────────────────────────────────────
# Temporal smoothing
# ─────────────────────────────────────────────────────────────────────────
TEMPORAL_WINDOW = 30      # Frames averaged to produce the smoothed density map
TRACK_HISTORY = 60        # Frames of trajectory history kept per track

# ─────────────────────────────────────────────────────────────────────────
# Streaming / rendering
# ─────────────────────────────────────────────────────────────────────────
TARGET_FPS = 20
JPEG_QUALITY = 75

# ─────────────────────────────────────────────────────────────────────────
# Movement classification thresholds (pixels/frame, after EMA smoothing)
# ─────────────────────────────────────────────────────────────────────────
SPEED_STANDING = 0.6      # |v| below this  -> "standing"
SPEED_SLOW = 2.5           # |v| below this  -> "slow" (otherwise "moving")

# ─────────────────────────────────────────────────────────────────────────
# Bottleneck detection
# ─────────────────────────────────────────────────────────────────────────
REGION_FLOW_MIN_TRACKS = 3     # Minimum live tracks in a cell to draw a flow arrow
BOTTLENECK_DENSITY_PCT = 0.65  # "Current" mode: density fraction-of-max threshold
BOTTLENECK_SPEED_MAX = 2.0     # "Current" mode: mean speed must fall below this
CONVERGENCE_THRESHOLD = 0.55   # "Predicted" mode: cosine similarity for inflow
BN_SCORE_DECAY = 0.99          # Per-cell persistence score decay factor per frame
BOTTLENECK_LOG_MAX = 300       # Max bottleneck timeline entries retained

# ─────────────────────────────────────────────────────────────────────────
# Analytics
# ─────────────────────────────────────────────────────────────────────────
ANALYTICS_WINDOW_SEC = 120     # Rolling window used for trend/insight computation
