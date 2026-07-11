"""
CrowdVision entry point.

Loads the YOLO model, starts the background camera-processing thread, and
runs the Flask/WebSocket dashboard server.

Usage:
    python main.py
Then open:
    http://localhost:5000
"""

import threading

from ultralytics import YOLO

from crowdvision import config
from crowdvision.camera import camera_loop
from crowdvision.server import create_app
from crowdvision.shared_state import SharedState


def main() -> None:
    print(f"[CrowdVision] Loading model '{config.MODEL_NAME}' ...")
    model = YOLO(config.MODEL_NAME)
    print("[CrowdVision] Model ready.")

    state = SharedState()

    capture_thread = threading.Thread(
        target=camera_loop, args=(config.SOURCE, model, state), daemon=True
    )
    capture_thread.start()

    app = create_app(state)
    print("[CrowdVision] Serving on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()
