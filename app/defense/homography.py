"""
Pixel ↔ real-court homography for a STATIC camera.

Computed once from 4 clicked court landmarks (paint corners) → 4 known court coords.
Reuses the numpy DLT solver in app/tracking/court.py (same math as cv2.findHomography for
the minimal 4-point case), so no OpenCV is required.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from app.tracking.court import _dlt_homography
from app.defense.court_model import DEST_POINTS


def compute_homography(pixel_points: list[list[float]],
                       court_points: list[tuple[float, float]] | None = None) -> np.ndarray:
    """H mapping image pixels → court feet. pixel_points are 4 clicks in landmark order."""
    src = np.array(pixel_points, dtype=np.float64)
    dst = np.array(court_points if court_points is not None else DEST_POINTS, dtype=np.float64)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("need exactly 4 pixel points and 4 court points")
    return _dlt_homography(src, dst)


def project(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Map one image pixel (x, y) → court feet (cx, cy)."""
    p = H @ np.array([x, y, 1.0])
    if abs(p[2]) < 1e-12:
        return (float("nan"), float("nan"))
    return (float(p[0] / p[2]), float(p[1] / p[2]))


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Vectorised: pts (N,2) image pixels → (N,2) court feet."""
    n = len(pts)
    homo = np.hstack([pts, np.ones((n, 1))])
    out = homo @ H.T
    out = out[:, :2] / out[:, 2:3]
    return out


def save_calibration(path: Path, pixel_points: list[list[float]], H: np.ndarray,
                     frame_w: int, frame_h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "pixel_points": pixel_points,
        "court_points": [list(p) for p in DEST_POINTS],
        "H": H.tolist(),
        "frame_w": frame_w,
        "frame_h": frame_h,
    }, indent=2))


def load_calibration(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    d["H"] = np.array(d["H"], dtype=np.float64)
    return d
