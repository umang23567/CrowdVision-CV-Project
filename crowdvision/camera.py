"""
Camera/video capture loop.

Runs on a dedicated background thread: reads frames from the configured
source (webcam index or video file, looping on end-of-file), pushes each
frame through the CrowdVisionPipeline, JPEG-encodes the annotated result,
and publishes the latest frame + stats into a shared, lock-protected state
object for the Flask/WebSocket layer to serve.
"""

import base64
import time

import cv2

from . import config
from .pipeline import CrowdVisionPipeline
from .shared_state import SharedState


def camera_loop(source, model, state: SharedState) -> None:
    """
    Continuously read frames from `source`, run them through the pipeline,
    and publish the annotated frame + stats into `state`.

    Loops back to the start of the video when a file source ends. Intended
    to be run as a daemon thread for the lifetime of the process.
    """
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"[CrowdVision] ERROR: Cannot open video source '{source}'")
        return

    pipeline = CrowdVisionPipeline()
    frame_interval = 1.0 / config.TARGET_FPS

    while True:
        loop_start = time.time()

        ok, frame = capture.read()
        if not ok:
            # Loop file-based sources back to the beginning instead of stopping.
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        bn_mode = state.get_control("bn_mode")
        annotated_frame, stats = pipeline.process_frame(frame, model, bn_mode)

        _, buffer = cv2.imencode(
            ".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )
        frame_b64 = base64.b64encode(buffer).decode()

        state.publish(frame_b64, stats)

        # Pace the loop to the target FPS.
        sleep_time = frame_interval - (time.time() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)

    capture.release()  # pragma: no cover — unreachable in normal operation
