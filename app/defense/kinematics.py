"""
Kinematics layer: tracked players (image space) → real-court trajectories + features.

Turns per-frame detections into smoothed (x, y) court trajectories in feet, then derives
velocity/speed, distance-to-rim, ball possession, and defender↔man matchups — the inputs
the event state machines run on. Pure numpy; fully testable on synthetic data.
"""
from __future__ import annotations
import itertools
import math

import numpy as np

from app.defense.homography import project_points
from app.defense.court_model import BASKET

# COCO keypoint indices (yolo11 pose output)
_L_ANKLE, _R_ANKLE = 15, 16
_KP_CONF = 0.3

# Above a real basketball sprint (~22 ft/s). Frame-to-frame motion faster than this is a
# ground-truth glitch (label swap / coordinate teleport), not human movement.
MAX_HUMAN_FTS = 24.0
# Ball-handler proxy hysteresis: a challenger must be this much tighter for this long to steal
# the "on-ball" label, so the inferred handler doesn't flicker between attackers.
HANDLER_SWITCH_MARGIN_FT = 1.5
HANDLER_HYSTERESIS_SECS = 0.3


def foot_pixel(box: list[float], keypoints: list | None) -> tuple[float, float]:
    """Best estimate of a player's ground contact point in image pixels."""
    if keypoints:
        la, ra = keypoints[_L_ANKLE], keypoints[_R_ANKLE]
        good = [k for k in (la, ra) if k[2] > _KP_CONF]
        if good:
            return (float(np.mean([k[0] for k in good])), float(np.mean([k[1] for k in good])))
    # fall back to bottom-centre of the box
    return ((box[0] + box[2]) / 2.0, box[3])


def smooth(series: np.ndarray, win: int = 5) -> np.ndarray:
    """Centred moving-average smoothing of an (N,2) trajectory (NaN-aware per axis)."""
    if len(series) < 3:
        return series
    win = min(win, len(series) if len(series) % 2 else len(series) - 1)
    if win < 3:
        return series
    pad = win // 2
    out = series.copy()
    for c in range(series.shape[1]):
        col = series[:, c]
        padded = np.pad(col, pad, mode="edge")
        kernel = np.ones(win) / win
        out[:, c] = np.convolve(padded, kernel, mode="valid")
    return out


def _median_filter(series: np.ndarray, win: int = 5) -> np.ndarray:
    """Per-axis centred median filter — knocks down isolated 1–2 frame coordinate spikes."""
    n = len(series)
    if n < win or win < 3:
        return np.asarray(series, dtype=np.float64).copy()
    pad = win // 2
    out = np.asarray(series, dtype=np.float64).copy()
    for c in range(series.shape[1]):
        col = np.pad(series[:, c], pad, mode="edge")
        out[:, c] = [np.median(col[i:i + win]) for i in range(n)]
    return out


def despike(raw: np.ndarray, fps: float, max_fts: float = MAX_HUMAN_FTS) -> np.ndarray:
    """
    Remove non-physical GT teleports from an (N,2) court trajectory.

    A median pre-filter clears short spikes; then any point whose displacement from the last
    *good* point implies a speed above `max_fts` is treated as a glitch and linearly
    interpolated across. After this the derived velocity can no longer spike to 100+ ft/s.
    """
    pts = _median_filter(np.asarray(raw, dtype=np.float64), 5)
    n = len(pts)
    if n < 3:
        return pts
    max_step = max_fts / fps
    good = [0]
    for i in range(1, n):
        prev = good[-1]
        d = math.hypot(pts[i, 0] - pts[prev, 0], pts[i, 1] - pts[prev, 1])
        # budget grows with the gap, so legitimate sustained motion (≤ max_fts) stays "good"
        if d <= max_step * (i - prev) + 1e-9:
            good.append(i)
    gi = np.array(good)
    out = pts.copy()
    for c in range(pts.shape[1]):
        out[:, c] = np.interp(np.arange(n), gi, pts[gi, c])
    return out


def ball_handler(states: list[dict], fps: float,
                 switch_margin: float = HANDLER_SWITCH_MARGIN_FT,
                 hold_secs: float = HANDLER_HYSTERESIS_SECS) -> list[str | None]:
    """
    Inferred on-ball offensive player per frame (proxy — the source data has no ball).

    Heuristic: the ball-handler is the attacker under the most pressure, i.e. with the
    smallest nearest-defender distance. A hysteresis filter only hands the label to a
    challenger that is clearly tighter (`switch_margin`) for `hold_secs`, so the handler
    doesn't flicker between players. Returns a list aligned to `states` (id or None).
    """
    tights: list[dict | None] = []
    for st in states:
        players = st["players"]
        offense = {pid: p["xy"] for pid, p in players.items() if p["role"] == "O"}
        defenders = [p["xy"] for p in players.values() if p["role"] == "D"]
        if offense and defenders:
            tights.append({pid: min(dist(oxy, dxy) for dxy in defenders)
                           for pid, oxy in offense.items()})
        else:
            tights.append(None)

    hold = max(1, int(round(hold_secs * fps)))
    out: list[str | None] = [None] * len(states)
    cur: str | None = None
    cand: str | None = None
    cand_run = 0
    for i, t in enumerate(tights):
        if not t:
            out[i] = cur
            continue
        best = min(t, key=t.get)
        if cur is None or cur not in t:
            cur, cand, cand_run = best, None, 0
        elif best != cur and (t[cur] - t[best]) >= switch_margin:
            cand_run = cand_run + 1 if cand == best else 1
            cand = best
            if cand_run >= hold:
                cur, cand, cand_run = best, None, 0
        else:
            cand, cand_run = None, 0
        out[i] = cur
    return out


def stable_matchups(states: list[dict]) -> dict[str, str]:
    """
    One defender↔man assignment for a whole possession (kills per-frame flicker).

    Brute-forces every assignment (3v3 → 6 permutations) and picks the one minimising the
    total *mean* pairwise distance over the possession's frames.
    """
    d_ids: set[str] = set()
    o_ids: set[str] = set()
    for st in states:
        for pid, p in st["players"].items():
            (d_ids if p["role"] == "D" else o_ids).add(pid)
    d_list, o_list = sorted(d_ids), sorted(o_ids)
    if not d_list or not o_list:
        return {}

    acc = {(d, o): [0.0, 0] for d in d_list for o in o_list}
    for st in states:
        players = st["players"]
        for d in d_list:
            if d not in players:
                continue
            for o in o_list:
                if o not in players:
                    continue
                a = acc[(d, o)]
                a[0] += dist(players[d]["xy"], players[o]["xy"])
                a[1] += 1
    cost = {k: (v[0] / v[1] if v[1] else 1e9) for k, v in acc.items()}

    best, best_cost = {}, float("inf")
    for perm in itertools.permutations(o_list, len(d_list)):
        c = sum(cost[(d, perm[k])] for k, d in enumerate(d_list))
        if c < best_cost:
            best_cost, best = c, {d: perm[k] for k, d in enumerate(d_list)}
    return best


def velocities(positions: np.ndarray, fps: float) -> np.ndarray:
    """Central-difference velocity (ft/s) for an (N,2) court trajectory → (N,2)."""
    n = len(positions)
    if n < 2:
        return np.zeros_like(positions)
    vel = np.gradient(positions, axis=0) * fps
    return vel


def dist(a: np.ndarray | tuple, b: np.ndarray | tuple) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def dist_to_rim(court_xy: tuple[float, float]) -> float:
    return dist(court_xy, BASKET)


def greedy_matchups(defenders: dict[int, tuple], offense: dict[int, tuple]) -> dict[int, int]:
    """Assign each defender to a unique nearest offensive player (greedy on distance)."""
    pairs = []
    for dpid, dxy in defenders.items():
        for opid, oxy in offense.items():
            pairs.append((dist(dxy, oxy), dpid, opid))
    pairs.sort()
    matched_d, matched_o, out = set(), set(), {}
    for d, dpid, opid in pairs:
        if dpid in matched_d or opid in matched_o:
            continue
        out[dpid] = opid
        matched_d.add(dpid)
        matched_o.add(opid)
    return out


def nearest_player(point: tuple, players: dict[int, tuple]) -> tuple[int | None, float]:
    """Return (player_id, distance) of the closest player to a point."""
    best_id, best_d = None, float("inf")
    for pid, xy in players.items():
        d = dist(point, xy)
        if d < best_d:
            best_id, best_d = pid, d
    return best_id, best_d


def project_court(H: np.ndarray, feet_px: list[tuple[float, float]]) -> np.ndarray:
    """Project a list of foot pixels → (N,2) court feet."""
    if not feet_px:
        return np.zeros((0, 2))
    return project_points(H, np.array(feet_px, dtype=np.float64))


def build_trajectories(frames: list[dict], H: np.ndarray, fps: float) -> dict[int, dict]:
    """
    frames: [{ts, players:[{id, team, box, keypoints}], ball_px?}]
    Returns per-id trajectory: {team, ts:[...], court:(N,2) smoothed, vel:(N,2), speed:[N]}.
    """
    # gather raw court positions per id over time
    by_id: dict[int, dict] = {}
    for fr in frames:
        for p in fr["players"]:
            fx, fy = foot_pixel(p["box"], p.get("keypoints"))
            cx, cy = project_points(H, np.array([[fx, fy]]))[0]
            d = by_id.setdefault(p["id"], {"team": p["team"], "ts": [], "raw": []})
            d["ts"].append(fr["ts"])
            d["raw"].append([float(cx), float(cy)])

    for pid, d in by_id.items():
        raw = np.array(d["raw"], dtype=np.float64)
        sm = smooth(raw)
        vel = velocities(sm, fps)
        d["court"] = sm
        d["vel"] = vel
        d["speed"] = np.hypot(vel[:, 0], vel[:, 1])
        del d["raw"]
    return by_id
