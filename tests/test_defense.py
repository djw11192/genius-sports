import numpy as np

from app.defense.homography import compute_homography, project_points
from app.defense.gt_loader import _cm_to_court, WIDTH_CENTER_CM, CM_PER_FT
from app.defense import kinematics as kin
from app.defense import events as ev
from app.defense.precompute import _top_per_possession


# ── homography (numpy DLT) ───────────────────────────────────────────────────
def test_homography_roundtrip_exact():
    Htrue = np.array([[12.0, 3.0, 600.0], [0.5, -9.0, 650.0], [0.0009, -0.004, 1.0]])
    court = np.array([[-8, 0], [8, 0], [8, 19], [-8, 19]], dtype=float)
    inv = np.linalg.inv(Htrue)
    px = (np.hstack([court, np.ones((4, 1))]) @ inv.T)
    px = px[:, :2] / px[:, 2:3]
    H = compute_homography(px.tolist(), court.tolist())
    back = project_points(H, px)
    assert np.abs(back - court).max() < 1e-6


# ── GT coordinate transform ──────────────────────────────────────────────────
def test_cm_to_court_axes_and_basket():
    # data X = depth (baseline→top), data Y = width (centred on WIDTH_CENTER_CM)
    x, y = _cm_to_court(157.5, WIDTH_CENTER_CM)
    assert abs(x) < 1e-6                        # width centre → court x≈0
    assert abs(y - 157.5 / CM_PER_FT) < 1e-6    # 157.5 cm into the court → basket depth in feet
    # width axis is mirrored to match the camera view: data-Y+ → court -x, at the baseline (y≈0)
    xr, yr = _cm_to_court(0.0, WIDTH_CENTER_CM + 305.0)
    assert xr < 0 and abs(yr) < 1e-6


# ── kinematics ───────────────────────────────────────────────────────────────
def test_velocity_constant_motion():
    fps = 10.0
    pos = np.array([[0, i] for i in range(10)], dtype=float)  # 1 ft per frame in +y
    v = kin.velocities(pos, fps)
    assert abs(v[5, 1] - 10.0) < 1e-6          # 1 ft/frame * 10 fps = 10 ft/s
    assert abs(v[5, 0]) < 1e-6


def test_greedy_matchups_unique_nearest():
    m = kin.greedy_matchups({"D1": (0, 0), "D2": (10, 0)}, {"O1": (1, 0), "O2": (11, 0)})
    assert m == {"D1": "O1", "D2": "O2"}


def test_despike_removes_teleport():
    fps = 25.0
    pos = np.array([[0.0, i * 0.2] for i in range(40)])   # ~5 ft/s
    pos[20] = [0.0, 20 * 0.2 + 12.0]                       # a 12 ft single-frame teleport
    clean = kin.despike(pos, fps)
    speed = np.hypot(*kin.velocities(kin.smooth(clean, 7), fps).T)
    assert speed.max() <= kin.MAX_HUMAN_FTS + 1e-6        # jitter no longer reads as a sprint


def test_ball_handler_picks_pressured_and_is_stable():
    fps = 25.0
    states = []
    for i in range(40):
        players = {
            "O1": {"role": "O", "xy": (0, 15)}, "O2": {"role": "O", "xy": (10, 15)},
            "D1": {"role": "D", "xy": (0, 13)},          # 2 ft on O1 (pressured)
            "D2": {"role": "D", "xy": (10, 28)},         # 13 ft off O2
        }
        if i in (20, 21):                                 # brief 2-frame blip onto O2
            players["D2"] = {"role": "D", "xy": (10, 15)}
        states.append({"ts": i / fps, "players": players})
    h = kin.ball_handler(states, fps)
    assert all(x == "O1" for x in h)                      # blip too short to flip the handler


def test_stable_matchups_assignment():
    states = [{"players": {
        "O1": {"role": "O", "xy": (0, 10)}, "O2": {"role": "O", "xy": (20, 10)},
        "D1": {"role": "D", "xy": (1, 10)}, "D2": {"role": "D", "xy": (19, 10)},
    }} for _ in range(20)]
    assert kin.stable_matchups(states) == {"D1": "O1", "D2": "O2"}


# ── event detectors ──────────────────────────────────────────────────────────
def _state(ts, players, matchups, handler, possession=0):
    return {"ts": ts, "players": players, "matchups": matchups,
            "handler": handler, "possession": possession}


def test_open_man_fires_for_offball_in_range_near_action():
    fps = 25.0
    states = []
    for i in range(40):
        players = {
            "O1": {"role": "O", "xy": (0.0, 15.0), "vel": (0, 0), "speed": 0},   # handler
            "D1": {"role": "D", "xy": (0.0, 13.0), "vel": (0, 0), "speed": 0},   # tight
            "O2": {"role": "O", "xy": (6.0, 16.0), "vel": (0, 0), "speed": 0},   # off-ball, in range, near action
            "D2": {"role": "D", "xy": (6.0, 26.0), "vel": (0, 0), "speed": 0},   # 10 ft → open
        }
        states.append(_state(i / fps, players, {"D1": "O1", "D2": "O2"}, "O1"))
    open_evs = [e for e in ev.detect(states, fps) if e["type"] == "open_man"]
    assert open_evs and open_evs[0]["blame_player"] == "D2" and open_evs[0]["subject_player"] == "O2"


def test_no_open_man_for_offball_spacer_far_from_action():
    fps = 25.0
    states = []
    for i in range(40):
        players = {
            "O1": {"role": "O", "xy": (0.0, 15.0), "vel": (0, 0), "speed": 0},   # handler
            "D1": {"role": "D", "xy": (0.0, 13.0), "vel": (0, 0), "speed": 0},
            "O3": {"role": "O", "xy": (-1.6, 46.0), "vel": (0, 0), "speed": 0},  # parked at the top
            "D3": {"role": "D", "xy": (-6.2, 24.0), "vel": (0, 0), "speed": 0},  # 22 ft away
        }
        states.append(_state(i / fps, players, {"D1": "O1", "D3": "O3"}, "O1"))
    # out of scoring range AND outside kick-out radius → not a breakdown
    assert [e for e in ev.detect(states, fps) if e["type"] == "open_man"] == []


def test_blow_by_fires_on_handler_drive():
    fps = 25.0
    states = []
    for i in range(40):
        oy = 25.0 - i * 0.6                       # handler drives toward the rim at 15 ft/s
        players = {
            "O1": {"role": "O", "xy": (0.0, oy), "vel": (0.0, -0.6 * fps), "speed": 0.6 * fps},
            "D1": {"role": "D", "xy": (0.0, 22.0), "vel": (0, 0), "speed": 0},   # high, beaten
        }
        states.append(_state(i / fps, players, {"D1": "O1"}, "O1"))
    blow = [e for e in ev.detect(states, fps) if e["type"] == "blow_by"]
    assert blow and blow[0]["blame_player"] == "D1" and blow[0]["subject_player"] == "O1"


def test_blow_by_rejects_jitter_teleport():
    fps = 25.0
    states = []
    for i in range(40):
        oy = 25.0 if i < 20 else 8.0              # a single 17 ft teleport (non-physical)
        spd = 0.0 if i != 20 else 17.0 * fps      # implied speed way over MAX_HUMAN_FTS
        players = {
            "O1": {"role": "O", "xy": (0.0, oy), "vel": (0.0, -spd), "speed": spd},
            "D1": {"role": "D", "xy": (0.0, 22.0), "vel": (0, 0), "speed": 0},
        }
        states.append(_state(i / fps, players, {"D1": "O1"}, "O1"))
    assert [e for e in ev.detect(states, fps) if e["type"] == "blow_by"] == []


def test_top_per_possession_keeps_one():
    cands = [
        {"possession": 0, "type": "open_man", "confidence": 0.9, "ts": 1.0},
        {"possession": 0, "type": "blow_by", "confidence": 0.6, "ts": 2.0},   # decisive → wins
        {"possession": 1, "type": "open_man", "confidence": 0.7, "ts": 5.0},
    ]
    out = _top_per_possession(cands)
    assert len(out) == 2
    assert {e["possession"]: e["type"] for e in out} == {0: "blow_by", 1: "open_man"}
    assert out[0]["possession_label"] == "Possession 1"
