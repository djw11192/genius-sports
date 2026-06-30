"""
Approximate court mapping for the top-down minimap (pure numpy, no OpenCV).

True per-frame homography from a moving broadcast camera needs robust court-line detection
(and, in production, fixed calibrated cameras — Second Spectrum's real edge). Without OpenCV
on this runtime we use a FIXED perspective assumption: a trapezoid covering the typical
visible court is mapped to a court rectangle via a DLT homography. Player foot positions are
projected through it. This is intentionally approximate and labelled as such in the UI — it
drifts when the camera pans/zooms.
"""
from __future__ import annotations
import numpy as np

# Source trapezoid as fractions of frame (W,H): a typical mid/wide broadcast court view.
# (top-left, top-right, bottom-right, bottom-left) — court is wider at the bottom (closer).
_SRC_FRAC = np.array([
    [0.30, 0.42],
    [0.70, 0.42],
    [0.97, 0.95],
    [0.03, 0.95],
], dtype=np.float32)

# Destination = normalised court rectangle (0..1, x along length, y along width).
_DST = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
], dtype=np.float32)


def _dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
        rows.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
    A = np.array(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


class CourtMapper:
    def __init__(self, frame_w: int, frame_h: int):
        src = _SRC_FRAC * np.array([frame_w, frame_h], dtype=np.float32)
        self.H = _dlt_homography(src, _DST)

    def project_foot(self, box: list[float]) -> list[float] | None:
        """Project a player's foot (bottom-centre of box) to court coords in [0,1]. None if off-court."""
        fx = (box[0] + box[2]) / 2.0
        fy = box[3]
        p = self.H @ np.array([fx, fy, 1.0])
        if abs(p[2]) < 1e-9:
            return None
        u, v = p[0] / p[2], p[1] / p[2]
        if -0.15 <= u <= 1.15 and -0.15 <= v <= 1.15:
            return [round(float(np.clip(u, 0, 1)), 3), round(float(np.clip(v, 0, 1)), 3)]
        return None
