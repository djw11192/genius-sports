"""
Defensive-analytics precompute (GT path — TrackID3x3 ground-truth coordinates).

Uses the dataset's per-frame court coordinates (offense/defense already labelled) as the
tracking source, then builds the analytics layer we actually care about: despiked + smoothed
court trajectories → velocity → an inferred ball-handler → possession-stable defender↔man
matchups → defensive-breakdown events, then surfaces only the single most significant
breakdown per possession with per-player attribution. No detection / tracking / homography
needed (the GT provides clean coordinates), so the demo is reliable and reproducible.

Run with:  make defense
"""
from __future__ import annotations
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from app.config import settings
from app.defense import gt_loader, kinematics as kin, events as ev
from app.defense.court_model import court_template

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

# When two breakdowns tie for a possession, prefer the more decisive (and rarer) one.
_PRIORITY = {"blow_by": 0, "open_man": 1}


def _top_per_possession(candidates: list[dict]) -> list[dict]:
    """Keep the single most significant breakdown per possession (decisive type, then
    confidence, then earliest), labelled for the feed."""
    best: dict[int, tuple] = {}
    for e in candidates:
        p = e["possession"]
        rank = (_PRIORITY.get(e["type"], 9), -e["confidence"], e["ts"])
        if p not in best or rank < best[p][0]:
            best[p] = (rank, e)
    events = [best[p][1] for p in sorted(best)]
    for e in events:
        e["possession_label"] = f"Possession {e['possession'] + 1}"
    return events


def _build_trajectories(frames: list[dict], fps: float) -> dict[str, dict]:
    """Per-id (e.g. 'O1') despiked + smoothed court trajectory + velocity, indexed by ts."""
    by_id: dict[str, dict] = defaultdict(lambda: {"ts": [], "raw": [], "meta": None})
    for fr in frames:
        for p in fr["players"]:
            d = by_id[p["id"]]
            d["meta"] = (p["color"], p["role"])
            d["ts"].append(fr["ts"])
            d["raw"].append(p["xy"])
    for pid, d in by_id.items():
        raw = np.array(d["raw"], dtype=np.float64)
        clean = kin.despike(raw, fps)        # remove non-physical GT teleports first
        sm = kin.smooth(clean, win=7)
        vel = kin.velocities(sm, fps)
        d["court"], d["vel"] = sm, vel
        d["speed"] = np.hypot(vel[:, 0], vel[:, 1])
        d["index"] = {t: i for i, t in enumerate(d["ts"])}
    return by_id


def _possession_index(frames: list[dict]) -> tuple[list[int], list[str]]:
    """Map each frame to a possession index (one per take); also return the take per possession."""
    idx_per_frame: list[int] = []
    take_per_poss: list[str] = []
    pi, last = -1, None
    for fr in frames:
        tk = fr.get("take", "?")
        if tk != last:
            pi += 1
            take_per_poss.append(tk)
            last = tk
        idx_per_frame.append(pi)
    return idx_per_frame, take_per_poss


def run() -> dict:
    takes = [t.strip() for t in settings.defense_takes.split(",") if t.strip()]
    frames, fps = gt_loader.load_takes(takes)
    if not frames:
        raise RuntimeError(f"No GT frames loaded for takes {takes}")

    traj = _build_trajectories(frames, fps)
    poss_idx, take_per_poss = _possession_index(frames)

    # ── per-frame state + render data ────────────────────────────────────────
    states: list[dict] = []
    out_frames: list[dict] = []
    t0 = time.time()
    for fr, pidx in zip(frames, poss_idx):
        ts = fr["ts"]
        pstate: dict[str, dict] = {}
        render = []
        for p in fr["players"]:
            d = traj[p["id"]]
            k = d["index"][ts]
            xy = (float(d["court"][k][0]), float(d["court"][k][1]))
            vel = (float(d["vel"][k][0]), float(d["vel"][k][1]))
            pstate[p["id"]] = {"role": p["role"], "xy": xy, "vel": vel, "speed": float(d["speed"][k])}
            render.append({"id": p["id"], "color": p["color"], "role": p["role"],
                           "court": [round(xy[0], 2), round(xy[1], 2)], "speed": round(float(d["speed"][k]), 1)})
        states.append({"ts": ts, "possession": pidx, "players": pstate})
        out_frames.append({"ts": ts, "possession": pidx, "players": render})

    # ── possession-stable matchups + inferred ball-handler (per possession) ──
    by_poss: dict[int, list[int]] = defaultdict(list)
    for i, pidx in enumerate(poss_idx):
        by_poss[pidx].append(i)
    for pidx, idxs in by_poss.items():
        sts = [states[i] for i in idxs]
        mm = kin.stable_matchups(sts)
        handlers = kin.ball_handler(sts, fps)
        for i, h in zip(idxs, handlers):
            states[i]["matchups"] = mm
            states[i]["handler"] = h
            out_frames[i]["matchups"] = mm
            out_frames[i]["handler"] = h

    # ── detect, then keep the single most significant breakdown per possession ─
    candidates = ev.detect(states, fps)
    events = _top_per_possession(candidates)

    possessions = [{"index": p, "take": take_per_poss[p],
                    "t_start": round(states[by_poss[p][0]]["ts"], 2),
                    "t_end": round(states[by_poss[p][-1]]["ts"], 2)}
                   for p in sorted(by_poss)]

    by_type: dict[str, int] = defaultdict(int)
    for e in events:
        by_type[e["type"]] += 1
    log.info("defense GT: %d frames (%.1fs) in %.1fs | %d possessions | %d candidates → %d surfaced %s",
             len(out_frames), out_frames[-1]["ts"], time.time() - t0,
             len(possessions), len(candidates), len(events), dict(by_type))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "takes": takes,
        "fps": fps,
        "source": "TrackID3x3 ground-truth coordinates (CC BY 4.0)",
        "duration": round(out_frames[-1]["ts"] + 1.0 / fps, 2),
        "court_template": court_template(),
        "possessions": possessions,
        "candidate_count": len(candidates),
        "frames": out_frames,
        "events": events,
    }


def main() -> None:
    data = run()
    out = settings.defense_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(data, fp, separators=(",", ":"), default=str)
    print(f"\n✓ Defense analytics → {out} ({out.stat().st_size/1e6:.2f} MB, "
          f"{len(data['frames'])} frames, {len(data['events'])} breakdowns over {data['duration']}s "
          f"[from {data['candidate_count']} candidates])")
    for e in data["events"]:
        print(f"   {e['possession_label']:14} @{e['ts']:5.1f}s  {e['type']:9} "
              f"blame {e['blame_player']}  {e['detail']}")
    print("  Run: make run")


if __name__ == "__main__":
    main()
