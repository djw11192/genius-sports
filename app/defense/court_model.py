"""
FIBA 3x3 half-court model in real-world feet.

Coordinate frame: origin at the centre of the baseline directly under the basket.
  x = along the baseline (court WIDTH, sideline-to-sideline),  range ≈ [-24.6, +24.6] ft
  y = from the baseline into the court (court DEPTH, toward the top),  range ≈ [0, 36.1] ft

A regulation FIBA 3x3 court is 15 m WIDE x 11 m DEEP (wider than it is deep) — i.e. the full
basketball court width with a single basket. (The TrackID3x3 ground-truth coordinates confirm
this: the left/right wings separate along one axis spanning ~15 m and the baseline→top along
the other spanning ~11 m, with the basket on the width centre-line near the baseline.)

These real coordinates are the basis for every kinematic/event computation (distances in feet,
speeds in ft/s).
"""
from __future__ import annotations
import math

M_TO_FT = 3.28084

# FIBA 3x3 court: 15 m WIDE (x) x 11 m DEEP (y), one basket.
COURT_WIDTH_FT = 15.0 * M_TO_FT    # ≈ 49.21  (sideline → sideline, the wide axis = x)
COURT_DEPTH_FT = 11.0 * M_TO_FT    # ≈ 36.09  (baseline → top = y)
HALF_WIDTH_FT = COURT_WIDTH_FT / 2.0   # ≈ 24.6

# Basket centre: 1.575 m from the inside of the baseline (FIBA), on the centre line.
BASKET = (0.0, 1.575 * M_TO_FT)    # ≈ (0, 5.17)
ARC_RADIUS_FT = 6.75 * M_TO_FT     # 2-point arc ≈ 22.15 ft from the basket

# Painted area ("the key"): 4.9 m wide, 5.8 m from baseline to the free-throw line.
PAINT_HALF_W_FT = (4.9 * M_TO_FT) / 2.0   # ≈ 8.04
FT_LINE_Y_FT = 5.8 * M_TO_FT              # ≈ 19.03

# Calibration landmarks — the 4 corners of the painted key (clearly visible, known coords).
# ORDER MATTERS: the calibration UI asks for these clicks in this order.
CALIBRATION_LANDMARKS = [
    ("Left baseline corner of the paint",  (-PAINT_HALF_W_FT, 0.0)),
    ("Right baseline corner of the paint", ( PAINT_HALF_W_FT, 0.0)),
    ("Right corner of the free-throw line",( PAINT_HALF_W_FT, FT_LINE_Y_FT)),
    ("Left corner of the free-throw line", (-PAINT_HALF_W_FT, FT_LINE_Y_FT)),
]

DEST_POINTS = [pt for _name, pt in CALIBRATION_LANDMARKS]


def _arc_polyline(n: int = 40) -> list[tuple[float, float]]:
    """The 2-point arc as a polyline (court coords), clipped to the court width."""
    pts = []
    for i in range(n + 1):
        # sweep the half-circle facing into the court
        ang = math.pi * (i / n)
        x = BASKET[0] + ARC_RADIUS_FT * math.cos(ang)
        y = BASKET[1] + ARC_RADIUS_FT * math.sin(ang)
        x = max(-HALF_WIDTH_FT, min(HALF_WIDTH_FT, x))
        pts.append((round(x, 2), round(y, 2)))
    return pts


def court_lines() -> list[list[tuple[float, float]]]:
    """Polylines (in court feet) for drawing the tactical minimap."""
    D, W2 = COURT_DEPTH_FT, HALF_WIDTH_FT
    pw, ftl = PAINT_HALF_W_FT, FT_LINE_Y_FT
    return [
        [(-W2, 0), (W2, 0)],                 # baseline (under the basket)
        [(-W2, D), (W2, D)],                 # top / back line
        [(-W2, 0), (-W2, D)],                # left sideline
        [(W2, 0), (W2, D)],                  # right sideline
        [(-pw, 0), (-pw, ftl), (pw, ftl), (pw, 0)],   # paint (key)
        _arc_polyline(),                     # 2-point arc
    ]


def court_template() -> dict:
    """Serialisable court description sent to the frontend minimap."""
    return {
        "length_ft": round(COURT_DEPTH_FT, 2),   # y-extent (baseline → top)
        "width_ft": round(COURT_WIDTH_FT, 2),    # x-extent (sideline → sideline)
        "half_width_ft": round(HALF_WIDTH_FT, 2),
        "basket": [round(BASKET[0], 2), round(BASKET[1], 2)],
        "arc_radius_ft": round(ARC_RADIUS_FT, 2),
        "ft_line_y": round(FT_LINE_Y_FT, 2),
        "lines": court_lines(),
        "landmarks": [{"name": n, "court": [round(p[0], 2), round(p[1], 2)]} for n, p in CALIBRATION_LANDMARKS],
    }
