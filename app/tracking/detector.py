"""
ONNX YOLO11 detection + pose, run with onnxruntime (torch-free).

Two models share a single 640x640 letterboxed input per frame:
  - pose model (yolo11m-pose): persons + 17 COCO keypoints   → output (1, 56, 8400)
  - general model (yolo11n):   used only for the ball (COCO 32) → output (1, 84, 8400)

All post-processing (decode, NMS, un-letterbox) is pure numpy.
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_IMGSZ = 640
_BALL_CLASS = 32  # COCO "sports ball"

# 17-keypoint COCO skeleton (pairs of keypoint indices) for drawing
COCO_SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),      # arms + shoulders
    (5, 11), (6, 12), (11, 12),                    # torso
    (11, 13), (13, 15), (12, 14), (14, 16),        # legs
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),  # head
]


def letterbox(img: np.ndarray, size: int = _IMGSZ) -> tuple[np.ndarray, float, float, float]:
    """Resize+pad an (H,W,3) RGB uint8 image to size x size. Returns blob + (r, dw, dh)."""
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2

    from PIL import Image
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas[top:top + nh, left:left + nw] = resized

    blob = canvas.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]  # (1,3,H,W)
    return np.ascontiguousarray(blob), r, dw, dh


def _xywh2xyxy(b: np.ndarray) -> np.ndarray:
    o = np.empty_like(b)
    o[:, 0] = b[:, 0] - b[:, 2] / 2
    o[:, 1] = b[:, 1] - b[:, 3] / 2
    o[:, 2] = b[:, 0] + b[:, 2] / 2
    o[:, 3] = b[:, 1] + b[:, 3] / 2
    return o


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    """Greedy NMS. boxes: (N,4) xyxy. Returns kept indices (highest score first)."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def _unletterbox_xy(xy: np.ndarray, r: float, dw: float, dh: float) -> np.ndarray:
    out = xy.copy().astype(np.float32)
    out[..., 0] = (out[..., 0] - dw) / r
    out[..., 1] = (out[..., 1] - dh) / r
    return out


class Detector:
    def __init__(self, pose_path: str | Path, ball_path: str | Path,
                 person_conf: float = 0.35, ball_conf: float = 0.15):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0  # let ORT pick
        self.pose = ort.InferenceSession(str(pose_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.ball = ort.InferenceSession(str(ball_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.pose_in = self.pose.get_inputs()[0].name
        self.ball_in = self.ball.get_inputs()[0].name
        # input sizes are baked into each exported model (pose=960, ball=640)
        self.pose_sz = self.pose.get_inputs()[0].shape[2]
        self.ball_sz = self.ball.get_inputs()[0].shape[2]
        self.person_conf = person_conf
        self.ball_conf = ball_conf

    def infer(self, img: np.ndarray) -> tuple[list[dict], dict | None]:
        """img: (H,W,3) RGB uint8. Returns (persons, ball)."""
        pblob, pr, pdw, pdh = letterbox(img, self.pose_sz)
        persons = self._decode_pose(self.pose.run(None, {self.pose_in: pblob})[0], pr, pdw, pdh)
        bblob, br, bdw, bdh = letterbox(img, self.ball_sz)
        ball = self._decode_ball(self.ball.run(None, {self.ball_in: bblob})[0], br, bdw, bdh)
        return persons, ball

    def _decode_pose(self, out: np.ndarray, r, dw, dh) -> list[dict]:
        p = out[0].T  # (8400, 56)
        scores = p[:, 4]
        mask = scores > self.person_conf
        p, scores = p[mask], scores[mask]
        if len(p) == 0:
            return []
        boxes = _xywh2xyxy(p[:, :4])
        kpts = p[:, 5:].reshape(-1, 17, 3)
        keep = nms(boxes, scores)
        result = []
        for i in keep:
            box = _unletterbox_xy(boxes[i].reshape(2, 2), r, dw, dh).reshape(4)
            kp = kpts[i].copy()
            kp[:, :2] = _unletterbox_xy(kp[:, :2], r, dw, dh)
            result.append({
                "box": [round(float(v), 1) for v in box],
                "conf": round(float(scores[i]), 3),
                "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in kp],
            })
        return result

    def _decode_ball(self, out: np.ndarray, r, dw, dh) -> dict | None:
        p = out[0].T  # (8400, 84)
        ball_scores = p[:, 4 + _BALL_CLASS]
        mask = ball_scores > self.ball_conf
        p, ball_scores = p[mask], ball_scores[mask]
        if len(p) == 0:
            return None
        boxes = _xywh2xyxy(p[:, :4])
        keep = nms(boxes, ball_scores)
        if not keep:
            return None
        i = keep[0]  # single most-confident ball
        box = _unletterbox_xy(boxes[i].reshape(2, 2), r, dw, dh).reshape(4)
        return {"box": [round(float(v), 1) for v in box], "conf": round(float(ball_scores[i]), 3)}
