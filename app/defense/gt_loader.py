"""
TrackID3x3 ground-truth loader.

The dataset already provides, per frame, the real-court coordinates (centimetres) of the
3 offensive (red/blue/pink) and 3 defensive (black/orange/yellow) players, plus pixel
bounding boxes (MOT format). We use these directly as the tracking source and focus on the
analytics layer — so no detection / tracking / homography is needed for the GT path.

CSV:  ground_truth/Indoor/coordinates_with_color/basket_<TAKE>.csv
        frame_number, x_O1red,y_O1red, ... x_D3yellow,y_D3yellow      (centimetres)
MOT:  ground_truth/Indoor/MOT/basket_<TAKE>_pre.txt
        frame, id, x, y, w, h, ...                                    (image pixels)

Coordinates are transformed into the FIBA-3x3 court model frame (feet, origin at the
baseline centre under the basket) used by court_model.py / kinematics.py / events.py.
"""
from __future__ import annotations
import csv
import io
import logging
import subprocess
from pathlib import Path

from app.config import settings

log = logging.getLogger(__name__)

_RAW = "https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Indoor"
_FPS = 25.0
CM_PER_FT = 30.48
# The CSV axes map to the court as: data X = DEPTH (baseline at x≈0 → top), data Y = WIDTH
# (sideline → sideline). Verified from the dataset's positional labels (O_left/O_right separate
# along Y; O_top is at max X) and a goal-side-defense check (94% with the basket here). The basket
# sits on the width centre-line, ~1.575 m into the court from the baseline.
WIDTH_CENTER_CM = 761.0     # data-Y centre (court width centre); basket sits here

# (column id, display colour, role)  — column order in the CSV
PLAYERS = [
    ("O1", "red", "O"), ("O2", "blue", "O"), ("O3", "pink", "O"),
    ("D1", "black", "D"), ("D2", "orange", "D"), ("D3", "yellow", "D"),
]


def _cm_to_court(x_cm: float, y_cm: float) -> tuple[float, float]:
    """
    CSV centimetres → court-model feet (origin at baseline centre under the basket).
    Court width (x_ft) comes from the CSV's Y axis; court depth (y_ft) from the CSV's X axis.
    """
    width_ft = (WIDTH_CENTER_CM - y_cm) / CM_PER_FT   # data Y → court x (mirrored to match camera L/R)
    depth_ft = x_cm / CM_PER_FT                        # data X → court y (baseline → top)
    return (width_ft, depth_ft)


def _fetch(url: str, cache: Path) -> str:
    if cache.exists():
        return cache.read_text()
    log.info("downloading GT %s", url)
    # curl uses the system cert store (urllib fails SSL verification in this env)
    res = subprocess.run(["curl", "-fsSL", url], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"failed to download {url}: {res.stderr[:200]}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(res.stdout)
    return res.stdout


def load_take(take: str, t_offset: float = 0.0) -> list[dict]:
    """
    Load one take (e.g. "S1T1"). Returns frames:
      [{ts, players:[{id, color, role, xy:(x_ft,y_ft)}]}]
    ts are offset by t_offset so multiple takes can be concatenated into one timeline.
    """
    cache_dir = settings.data_dir / "gt"
    text = _fetch(f"{_RAW}/coordinates_with_color/basket_{take}.csv", cache_dir / f"{take}.csv")
    rows = list(csv.DictReader(io.StringIO(text)))

    frames = []
    for r in rows:
        fn = int(float(r["frame_number"]))
        ts = round(t_offset + (fn - 1) / _FPS, 3)
        players = []
        for pid, color, role in PLAYERS:
            key = f"{pid}{color}"
            xs, ys = r.get(f"x_{key}"), r.get(f"y_{key}")
            if not xs or not ys:
                continue
            xy = _cm_to_court(float(xs), float(ys))
            players.append({"id": pid, "color": color, "role": role,
                            "xy": [round(xy[0], 2), round(xy[1], 2)]})
        frames.append({"ts": ts, "take": take, "players": players})
    log.info("loaded GT take %s: %d frames", take, len(frames))
    return frames


def load_takes(takes: list[str]) -> tuple[list[dict], float]:
    """Concatenate multiple takes into one continuous timeline (same court system)."""
    all_frames: list[dict] = []
    offset = 0.0
    for tk in takes:
        fr = load_take(tk, t_offset=offset)
        all_frames.extend(fr)
        if fr:
            offset = fr[-1]["ts"] + 1.0 / _FPS
    return all_frames, _FPS
