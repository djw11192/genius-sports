"""
Lightweight SORT-style multi-object tracker (pure numpy, no scipy/torch).

Greedy IoU association + constant-velocity prediction gives each player a persistent
track ID across frames. Good enough for a broadcast demo; IDs can swap on hard cuts or
long occlusions (an honest limitation of single-camera broadcast tracking).
"""
from __future__ import annotations
import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4), xyxy → (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


class _Track:
    __slots__ = ("id", "box", "vel", "time_since_update", "hits")

    def __init__(self, track_id: int, box: np.ndarray):
        self.id = track_id
        self.box = box.astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)  # center velocity
        self.time_since_update = 0
        self.hits = 1

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    def predict(self) -> np.ndarray:
        pred = self.box.copy()
        pred[[0, 2]] += self.vel[0]
        pred[[1, 3]] += self.vel[1]
        return pred

    def update(self, box: np.ndarray) -> None:
        new_c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        self.vel = 0.6 * self.vel + 0.4 * (new_c - self.center)
        self.box = box.astype(np.float32)
        self.time_since_update = 0
        self.hits += 1


class MultiObjectTracker:
    def __init__(self, iou_thr: float = 0.3, max_age: int = 12, min_hits: int = 2):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, det_boxes: list[list[float]]) -> list[tuple[int, list[float]]]:
        """Feed this frame's detection boxes (xyxy). Returns [(track_id, box), ...] for confirmed tracks."""
        dets = np.array(det_boxes, dtype=np.float32) if det_boxes else np.zeros((0, 4), np.float32)
        preds = np.array([t.predict() for t in self._tracks], dtype=np.float32) if self._tracks else np.zeros((0, 4), np.float32)

        matched_tracks, matched_dets = set(), set()
        if len(preds) and len(dets):
            iou = _iou(preds, dets)
            # greedy: repeatedly take the highest remaining IoU pair
            while True:
                ti, di = np.unravel_index(np.argmax(iou), iou.shape)
                if iou[ti, di] < self.iou_thr:
                    break
                self._tracks[ti].update(dets[di])
                matched_tracks.add(ti)
                matched_dets.add(di)
                iou[ti, :] = -1
                iou[:, di] = -1

        # unmatched tracks → age out
        survivors = []
        for idx, t in enumerate(self._tracks):
            if idx not in matched_tracks:
                t.time_since_update += 1
                t.box = t.predict()
            if t.time_since_update <= self.max_age:
                survivors.append(t)
        self._tracks = survivors

        # unmatched detections → new tracks
        for di in range(len(dets)):
            if di not in matched_dets:
                self._tracks.append(_Track(self._next_id, dets[di]))
                self._next_id += 1

        return [
            (t.id, [round(float(v), 1) for v in t.box])
            for t in self._tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]
