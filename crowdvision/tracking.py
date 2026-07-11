"""
Lightweight ByteTrack-style multi-object tracker.

Implements the core ByteTrack idea in simplified form: two-stage IoU
association where high-confidence detections are matched first, and
low-confidence detections (plus tracks left unmatched at high confidence)
are re-matched in a second, looser pass. Per-track velocity is estimated
with EMA smoothing rather than a full Kalman filter.

Each track is a plain dict (kept intentionally simple / JSON-serialisable
minus the deques) with these fields:
    id, box, lost, velocity, speed_history, history,
    first_seen, stationary_start, was_standing
"""

import collections
import math
import time
from typing import Dict, List, Sequence, Set, Tuple

from . import config

Box = Tuple[int, int, int, int]
Detection = Tuple[int, int, int, int, float]  # x1, y1, x2, y2, confidence


class SimpleByteTracker:
    """A minimal two-stage IoU tracker following the ByteTrack association strategy."""

    def __init__(
        self,
        max_lost: int = 30,
        iou_hi: float = 0.35,
        iou_lo: float = 0.15,
        high_conf: float = 0.50,
    ):
        self.max_lost = max_lost
        self.iou_hi = iou_hi
        self.iou_lo = iou_lo
        self.high_conf = high_conf
        self._next_id = 1
        self._tracks: Dict[int, dict] = {}

    # ── Geometry helpers ──────────────────────────────────────────────
    @staticmethod
    def _iou(box_a: Box, box_b: Box) -> float:
        ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
        ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        union = (
            (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
            + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
            - inter
        )
        return inter / union if union > 0 else 0.0

    def _match(
        self, track_ids: List[int], dets: List[Tuple[Box, float]], thresh: float
    ):
        """Greedy IoU matching between existing tracks and a set of detections."""
        if not track_ids or not dets:
            return {}, set(track_ids), list(range(len(dets)))

        import numpy as np

        iou_matrix = np.zeros((len(track_ids), len(dets)))
        for i, tid in enumerate(track_ids):
            for j, (box, _conf) in enumerate(dets):
                iou_matrix[i, j] = self._iou(self._tracks[tid]["box"], box)

        matched: Dict[int, int] = {}
        used_tracks: Set[int] = set()
        used_dets: Set[int] = set()
        while iou_matrix.size:
            idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            if iou_matrix[idx] < thresh:
                break
            ti, di = idx
            if ti in used_tracks or di in used_dets:
                iou_matrix[ti, di] = 0
                continue
            matched[track_ids[ti]] = di
            used_tracks.add(ti)
            used_dets.add(di)
            iou_matrix[ti, :] = 0
            iou_matrix[:, di] = 0

        unmatched_tracks = set(track_ids) - set(matched.keys())
        unmatched_dets = [i for i in range(len(dets)) if i not in used_dets]
        return matched, unmatched_tracks, unmatched_dets

    # ── Public API ─────────────────────────────────────────────────────
    def update(self, boxes_confs: Sequence[Detection]) -> List[dict]:
        """
        Advance the tracker by one frame.

        Args:
            boxes_confs: list of (x1, y1, x2, y2, confidence) detections.

        Returns:
            List of currently-active track dicts (lost == 0).
        """
        high_conf_dets = [(b[:4], b[4]) for b in boxes_confs if b[4] >= self.high_conf]
        low_conf_dets = [(b[:4], b[4]) for b in boxes_confs if b[4] < self.high_conf]

        active_ids = [tid for tid, t in self._tracks.items() if t["lost"] == 0]
        lost_ids = [tid for tid, t in self._tracks.items() if t["lost"] > 0]

        # Stage 1: match active tracks against high-confidence detections only.
        stage1_matches, _, unmatched_hi_idx = self._match(active_ids, high_conf_dets, self.iou_hi)

        # Stage 2: unmatched active tracks + lost tracks vs. leftover high-conf + low-conf dets.
        stage2_candidates = [tid for tid in active_ids if tid not in stage1_matches] + lost_ids
        leftover_hi = [high_conf_dets[i] for i in unmatched_hi_idx]
        stage2_matches, unmatched_track_ids, _ = self._match(
            stage2_candidates, leftover_hi + low_conf_dets, self.iou_lo
        )

        for tid, det_idx in stage1_matches.items():
            self._apply_match(tid, high_conf_dets[det_idx][0])

        combined_stage2_dets = leftover_hi + low_conf_dets
        for tid, det_idx in stage2_matches.items():
            if det_idx < len(combined_stage2_dets):
                self._apply_match(tid, combined_stage2_dets[det_idx][0])

        for tid in unmatched_track_ids:
            self._tracks[tid]["lost"] += 1

        # Spawn new tracks for any high-confidence detection nobody claimed.
        used_hi_indices = set(stage1_matches.values())
        for i, (box, _conf) in enumerate(high_conf_dets):
            if i in used_hi_indices:
                continue
            self._spawn_track(box)

        # Drop tracks that have been lost for too long.
        self._tracks = {k: v for k, v in self._tracks.items() if v["lost"] <= self.max_lost}

        return [t for t in self._tracks.values() if t["lost"] == 0]

    # ── Internal helpers ───────────────────────────────────────────────
    def _spawn_track(self, box: Box) -> None:
        cx = (box[0] + box[2]) // 2
        cy = (box[1] + box[3]) // 2
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = {
            "id": tid,
            "box": box,
            "lost": 0,
            "velocity": (0.0, 0.0),
            "speed_history": collections.deque(maxlen=10),
            "history": collections.deque([(cx, cy)], maxlen=config.TRACK_HISTORY),
            "first_seen": time.time(),
            "stationary_start": None,
            "was_standing": False,
        }

    def _apply_match(self, tid: int, box: Box) -> None:
        """Update a track with a newly matched box: velocity (EMA), history, standing state."""
        track = self._tracks[tid]
        old_cx = (track["box"][0] + track["box"][2]) // 2
        old_cy = (track["box"][1] + track["box"][3]) // 2
        new_cx = (box[0] + box[2]) // 2
        new_cy = (box[1] + box[3]) // 2

        raw_vx, raw_vy = new_cx - old_cx, new_cy - old_cy
        vx, vy = track["velocity"]
        track["velocity"] = (0.6 * vx + 0.4 * raw_vx, 0.6 * vy + 0.4 * raw_vy)

        speed = math.hypot(*track["velocity"])
        track["speed_history"].append(speed)
        track["box"] = box
        track["lost"] = 0
        track["history"].append((new_cx, new_cy))

        if speed < config.SPEED_STANDING:
            if track["stationary_start"] is None:
                track["stationary_start"] = time.time()
            track["was_standing"] = True
        else:
            # Transition: track was standing and has now started moving again.
            # Flag this as a turnaround candidate for the analytics layer to consume.
            if track["was_standing"] and track["stationary_start"] is not None:
                track["_resume_stationary_start"] = track["stationary_start"]
                track["_resume_time"] = time.time()
            track["stationary_start"] = None


def classify_movement(track: dict) -> str:
    """Classify a track's current movement state from its smoothed speed."""
    speed = math.hypot(*track["velocity"])
    if speed < config.SPEED_STANDING:
        return "standing"
    if speed < config.SPEED_SLOW:
        return "slow"
    return "moving"
