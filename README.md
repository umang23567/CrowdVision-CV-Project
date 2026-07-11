# CrowdVision

**Intelligent Crowd Analysis System** — real-time density heatmaps, crowd
counting, movement classification, and dual-mode bottleneck detection from
a single fixed-camera video feed, streamed live to a browser dashboard.

Built on YOLO26L for person detection and a custom ByteTrack-style tracker.
No wearable sensors or GPS required.

## Features

- **Person detection** — YOLO26L, used off-the-shelf (see [Design Notes](#design-notes)).
- **Density heatmaps** — whole-frame Gaussian KDE, with both a temporally
  smoothed short-term view and an EMA-based long-term cumulative view.
- **Multi-object tracking** — a lightweight two-stage IoU tracker (ByteTrack
  strategy) with EMA-smoothed per-track velocity.
- **Movement classification** — each track is labeled `standing`, `slow`,
  or `moving` based on its smoothed speed.
- **Dual-mode bottleneck detection**
  - *Current*: cells that are both dense and slow right now.
  - *Predicted*: cells with converging inflow from neighbouring cells,
    anticipating congestion 2-3 seconds ahead.
- **Rolling analytics** — density trend, flow pattern, bottleneck duration
  log, and turnaround events (a track resuming movement after being
  stationary), all over a configurable rolling window.
- **Live dashboard** — Flask + WebSocket backend streaming annotated video,
  heatmap thumbnails, the density grid, and event logs to the browser.

## Project Layout

```
crowdvision/
├── main.py                       # Entry point: loads model, starts camera thread, runs server
├── requirements.txt
├── crowdvision/
│   ├── config.py                 # All tunable constants in one place
│   ├── density.py                # Density map (KDE) generation + grid counts
│   ├── tracking.py               # SimpleByteTracker + movement classification
│   ├── bottleneck.py              # Flow analysis + current/predicted bottleneck detection
│   ├── analytics.py              # Rolling time-series, trends, bottleneck & turnaround logs
│   ├── rendering.py              # OpenCV overlay drawing + heatmap thumbnail encoding
│   ├── pipeline.py                # Wires detection → density → tracking → bottleneck → render
│   ├── camera.py                  # Background video-capture loop driving the pipeline
│   ├── shared_state.py            # Thread-safe state shared between camera thread and Flask
│   ├── server.py                  # Flask app: dashboard route, control endpoint, WebSocket
│   └── templates/
│       └── dashboard.html         # Browser dashboard UI (HTML/CSS/JS)
```

Each module has a single, clearly-scoped responsibility, so the detection
backbone, tracker, bottleneck strategy, or dashboard can each be modified
independently without touching the others.

## Setup

```bash
pip install -r requirements.txt
```

Place your YOLO weights (`yolo26l.pt` by default) and video source in the
project directory, or update `crowdvision/config.py`:

```python
SOURCE = "your_video.mp4"     # or an integer webcam index, e.g. 0
MODEL_NAME = "yolo26l.pt"
```

## Run

```bash
python main.py
```

Then open **http://localhost:5000** in a browser.

## Configuration

All tunable parameters — detection confidence, grid size, movement speed
thresholds, bottleneck thresholds, temporal smoothing windows, analytics
window length — live in `crowdvision/config.py` with inline documentation
for each.

## Design Notes

These notes summarize decisions documented in more detail in the project
report:

- **Off-the-shelf YOLO26L, not fine-tuned.** Used directly with its
  pretrained person-class weights — no domain-specific fine-tuning on the
  Mall Dataset was needed to hit the detection targets.
- **Whole-frame KDE over per-object density stamping.** A single global
  Gaussian blur (sigma scaled to frame size) avoids the perspective-distortion
  bias that a fixed per-object sigma would introduce in a scene with strong
  depth variation (head sizes range from ~30px in the foreground to ~8px in
  the background).
- **Current-mode bottleneck gating.** A cell is only eligible to be flagged
  as a "current" bottleneck if it contains at least one live track. Without
  this gate, the temporally-smoothed density map keeps a cell looking dense
  for a while after people leave it, and an empty cell's mean speed of zero
  always satisfies the "slow" condition — producing persistent false
  positives.
- **EMA velocity instead of a full Kalman filter.** Sufficient for
  grid-level flow classification and bottleneck prediction on this scene,
  at a fraction of the computational cost.

## Evaluation Summary

Measured on the Mall Dataset's 300-frame test split (see the accompanying
report for full methodology):

| Module           | Metric    | Value | Target  |
|-------------------|-----------|-------|---------|
| Crowd counting    | MAE       | 3.2   | ≤ 3.5   |
| Person detection  | Precision | 83.2% | ≥ 80%   |
| Person detection  | Recall    | 77.1% | ≥ 75%   |
| Runtime           | FPS       | 22    | ≥ 15    |
| Tracking          | MOTA      | 0.71  | —       |
| Tracking          | IDF1      | 0.74  | —       |

## Future Work

- Occlusion-robust detection (e.g. top-down view normalisation) for the
  corridor centre, where recall currently drops.
- Cumulative daily heatmaps for long-term spatial trend analysis.
- Dense optical flow + an anomaly detector (e.g. Isolation Forest) for
  per-cell speed-anomaly detection (sudden dispersals, counter-flow).
- A unified operator dashboard aggregating heatmaps, flow insights, and
  alert logs with exportable session reports.
