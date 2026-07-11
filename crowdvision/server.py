"""
Flask web layer: serves the dashboard page, a small control endpoint for
runtime toggles (bottleneck mode, heatmap view), and the WebSocket stream
that pushes annotated frames + stats to the browser.
"""

import json
import time

from flask import Flask, render_template
from flask_sock import Sock

from . import config
from .shared_state import SharedState


def create_app(state: SharedState) -> Flask:
    """Build and configure the Flask app around a given SharedState instance."""
    app = Flask(__name__)
    sock = Sock(app)

    @app.route("/")
    def index():
        return render_template(
            "dashboard.html", grid_rows=config.GRID_ROWS, grid_cols=config.GRID_COLS
        )

    @app.route("/control/<cmd>/<val>")
    def control(cmd, val):
        """Runtime toggles set from the dashboard's UI buttons."""
        if cmd == "bn_mode" and val in ("current", "predicted"):
            state.set_control("bn_mode", val)
        if cmd == "hm_view" and val in ("frame", "cumulative"):
            state.set_control("hm_view", val)
        return {"ok": True, "control": state.control_snapshot()}

    @sock.route("/ws")
    def stream(ws):
        """Push the latest annotated frame + stats to the browser at ~TARGET_FPS."""
        while True:
            frame_b64, stats = state.snapshot()
            if frame_b64:
                ws.send(json.dumps({"frame": frame_b64, **stats}))
            time.sleep(0.5 / config.TARGET_FPS)

    return app
