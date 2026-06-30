"""
Defensive-breakdown event detectors (deterministic state machines on court coordinates).

Per-frame state (built by precompute from the GT loader + kinematics):
  {ts, possession, players:{id:{role('O'|'D'), xy:(x,y)ft, vel:(vx,vy), speed}},
   matchups:{def:off},            # possession-stable assignment
   handler:'O?'|None}             # inferred on-ball attacker (proxy — no ball in source data)

Only two detectors, both anchored to the ball-handler so we judge defense relative to the
live action (not off-ball spacing) and never on a coordinate glitch:
  - blow_by  → the handler drives past a beaten on-ball defender (physical drive only)
  - open_man → an off-ball man in scoring range, near the action, left unguarded

Each event: {ts, type, blame_player, subject_player, detail, distance_ft, confidence, possession}.
"""
from __future__ import annotations
import math

from app.defense.court_model import BASKET, ARC_RADIUS_FT
from app.defense.kinematics import MAX_HUMAN_FTS

# ── blow-by (handler beats their man to the rim) ──────────────────────────────
DRIVE_SPEED_FTS = 10.0       # handler's toward-rim speed to count as a live drive
DRIVE_WINDOW_SECS = 0.4      # look-back window the drive must be sustained over
DRIVE_MIN_DROP_FT = 4.5      # rim-distance the handler must erase across the window (~11 ft/s)

# ── open man / late closeout (off-ball man left unguarded) ────────────────────
OPEN_FT = 8.0                # nearer than this = guarded
OPEN_MAX_FT = 15.0           # farther than this = pure spacing / wrong matchup, not a breakdown
OPEN_MIN_SECS = 0.6          # must stay open this long
ACTION_RADIUS_FT = 18.0      # the open man must be within kick-out range of the ball-handler

COOLDOWN_SECS = 3.5          # suppress repeat flags of the same type+player


def _proj_t(a, b, c) -> float:
    """Projection parameter of point b onto segment a→c (0 at a, 1 at c)."""
    dx, dy = c[0] - a[0], c[1] - a[1]
    den = dx * dx + dy * dy
    if den < 1e-9:
        return 0.0
    return ((b[0] - a[0]) * dx + (b[1] - a[1]) * dy) / den


def _goalside(defender, handler) -> bool:
    """Defender is roughly between the handler and the basket."""
    return 0.0 < _proj_t(handler, defender, BASKET) < 1.2


def _rim_dist(xy) -> float:
    return math.hypot(BASKET[0] - xy[0], BASKET[1] - xy[1])


def _toward_rim_speed(xy, vel) -> float:
    rx, ry = BASKET[0] - xy[0], BASKET[1] - xy[1]
    n = math.hypot(rx, ry) or 1.0
    return (vel[0] * rx + vel[1] * ry) / n


def detect(states: list[dict], fps: float) -> list[dict]:
    events: list[dict] = []
    cooldown: dict[tuple, float] = {}
    open_since: dict[str, float] = {}
    win = max(1, int(round(DRIVE_WINDOW_SECS * fps)))

    def emit(ts, etype, blame, subject, detail, distance, conf, possession):
        key = (etype, blame)
        if ts - cooldown.get(key, -1e9) < COOLDOWN_SECS:
            return
        cooldown[key] = ts
        events.append({
            "ts": round(ts, 2), "type": etype, "blame_player": blame, "subject_player": subject,
            "detail": detail, "distance_ft": round(distance, 1) if distance is not None else None,
            "confidence": round(conf, 2), "possession": possession,
        })

    for i, st in enumerate(states):
        players = st["players"]
        matchups = st.get("matchups", {})          # def -> off (possession-stable)
        def_of_off = {o: d for d, o in matchups.items()}
        handler = st.get("handler")
        ts = st["ts"]
        possession = st.get("possession", 0)

        # ── 1) BLOW-BY — the ball-handler drives past a beaten on-ball defender ──
        if handler and handler in players and i >= win:
            dpid = def_of_off.get(handler)
            past = states[i - win]["players"]
            if dpid and dpid in players and handler in past and dpid in past:
                op_now, op_then = players[handler], past[handler]
                # window must be a real, physically-plausible drive (no GT jitter)
                window_ok = all(
                    states[k]["players"].get(handler, {}).get("speed", 1e9) <= MAX_HUMAN_FTS
                    for k in range(i - win, i + 1)
                )
                drop = _rim_dist(op_then["xy"]) - _rim_dist(op_now["xy"])
                driving = _toward_rim_speed(op_now["xy"], op_now["vel"])
                if (window_ok and drop >= DRIVE_MIN_DROP_FT and driving >= DRIVE_SPEED_FTS
                        and _goalside(past[dpid]["xy"], op_then["xy"])          # def started goal-side
                        and _rim_dist(op_now["xy"]) < _rim_dist(players[dpid]["xy"]) - 1.0):  # now beaten
                    emit(ts, "blow_by", dpid, handler,
                         f"beaten on a drive to the rim ({driving:.0f} ft/s)", None,
                         min(1.0, driving / 22.0 + 0.4), possession)

        # ── 2) OPEN MAN — an off-ball man in scoring range, near the action ─────
        for opid, op in players.items():
            if op["role"] != "O" or opid == handler:
                continue
            dpid = def_of_off.get(opid)
            if dpid is None or dpid not in players:
                open_since.pop(opid, None)
                continue
            sep = math.dist(op["xy"], players[dpid]["xy"])
            in_range = _rim_dist(op["xy"]) <= ARC_RADIUS_FT
            near_action = handler in players and math.dist(op["xy"], players[handler]["xy"]) <= ACTION_RADIUS_FT
            if OPEN_FT <= sep <= OPEN_MAX_FT and in_range and near_action:
                open_since.setdefault(opid, ts)
                if ts - open_since[opid] >= OPEN_MIN_SECS:
                    emit(ts, "open_man", dpid, opid, f"left their man open by {sep:.0f} ft in scoring range",
                         sep, min(1.0, (sep - OPEN_FT) / 6.0 + 0.5), possession)
            else:
                open_since.pop(opid, None)

    return events
