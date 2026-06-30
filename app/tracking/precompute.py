"""
Player-tracking precompute pass (offline, zero-token, torch-free).

Extracts dense frames from the clip, runs ONNX YOLO pose detection + ball detection,
tracks players (persistent IDs), assigns teams by jersey colour, best-effort jersey
numbers, and an approximate court projection — writing data/cache/tracks.json which the
dashboard overlays on the video (synced to the master video clock).

Run with:  make track   (or:  python -m app.tracking.precompute)
"""
from __future__ import annotations
import json
import logging
import shutil
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import settings
from app.tracking.detector import Detector
from app.tracking.tracker import MultiObjectTracker, _iou
from app.tracking.teams import torso_color, assign_teams, TEAM_COLORS
from app.tracking.jersey import JerseyReader
from app.tracking.court import CourtMapper

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

_FRAMES_DIR = settings.data_dir / "track_frames"


def _extract_frames(fps: float) -> list[Path]:
    _FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(_FRAMES_DIR.glob("f_*.jpg"))
    if existing:
        log.info("%d tracking frames already extracted, reusing", len(existing))
        return existing
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    log.info("extracting tracking frames at %.1f fps …", fps)
    subprocess.run([
        ffmpeg, "-i", str(settings.clip_path), "-vf", f"fps={fps}",
        "-q:v", "3", str(_FRAMES_DIR / "f_%05d.jpg"),
        "-hide_banner", "-loglevel", "warning",
    ], check=True)
    frames = sorted(_FRAMES_DIR.glob("f_*.jpg"))
    log.info("extracted %d frames", len(frames))
    return frames


def run() -> dict:
    if not settings.clip_path.exists():
        raise RuntimeError("Clip not found. Run: make fetch")
    if not (settings.pose_model_path.exists() and settings.ball_model_path.exists()):
        raise RuntimeError("ONNX models missing. Run: make models")

    fps = settings.tracking_fps
    frames = _extract_frames(fps)
    det = Detector(settings.pose_model_path, settings.ball_model_path,
                   person_conf=settings.tracking_person_conf, ball_conf=settings.tracking_ball_conf)
    # min_hits=1 shows every confident detection immediately (broadcast pans churn IDs, so
    # waiting for 2 hits drops most players); looser IoU tolerates fast camera motion.
    tracker = MultiObjectTracker(iou_thr=0.25, max_age=10, min_hits=1)
    jersey = JerseyReader()

    # discover frame size + court mapper from the first frame
    first = np.asarray(Image.open(frames[0]).convert("RGB"))
    fh, fw = first.shape[:2]
    min_box_h = settings.tracking_min_box_frac * fh
    court_top = settings.tracking_court_top_frac * fh
    court_bot = settings.tracking_court_bottom_frac * fh
    court = CourtMapper(fw, fh)

    track_colors: dict[int, list] = defaultdict(list)
    track_numbers: dict[int, list] = defaultdict(list)
    frame_records: list[dict] = []

    t0 = time.time()
    for fi, fpath in enumerate(frames):
        clip_ts = round(fi / fps, 3)
        img = np.asarray(Image.open(fpath).convert("RGB"))
        persons, ball = det.infer(img)
        # keep players that are tall enough AND whose feet land on the visible court band
        persons = [
            p for p in persons
            if (p["box"][3] - p["box"][1]) >= min_box_h and court_top <= p["box"][3] <= court_bot
        ]

        tracked = tracker.update([p["box"] for p in persons])  # [(id, box)]

        # attach keypoints/colour/number by matching each tracked box to its detection
        det_boxes = np.array([p["box"] for p in persons], dtype=np.float32) if persons else np.zeros((0, 4), np.float32)
        players = []
        for tid, box in tracked:
            kpts = None
            if len(det_boxes):
                ious = _iou(np.array([box], dtype=np.float32), det_boxes)[0]
                j = int(ious.argmax())
                if ious[j] > 0.3:
                    kpts = persons[j]["keypoints"]
            col = torso_color(img, box)
            if col is not None:
                track_colors[tid].append(col)
            if jersey.available and fi % 4 == 0:
                num = jersey.read(img, box)
                if num:
                    track_numbers[tid].append(num)
            players.append({
                "id": tid, "box": box, "keypoints": kpts,
                "court": court.project_foot(box),
            })
        rec = {"clip_ts": clip_ts, "players": players}
        if ball:
            rec["ball"] = ball["box"]
        frame_records.append(rec)
        if fi % 40 == 0:
            log.info("  frame %d/%d (%.1fs)  players=%d  ball=%s",
                     fi, len(frames), clip_ts, len(players), "y" if ball else "n")

    # team assignment (per-track, stable) + jersey majority vote
    teams = assign_teams(track_colors)
    numbers = {tid: max(set(v), key=v.count) for tid, v in track_numbers.items() if v}
    for rec in frame_records:
        for p in rec["players"]:
            p["team"] = teams.get(p["id"], "A")
            if p["id"] in numbers:
                p["number"] = numbers[p["id"]]

    elapsed = time.time() - t0
    n_ball = sum(1 for r in frame_records if "ball" in r)
    log.info("tracked %d frames in %.0fs | %d unique tracks | ball in %d frames",
             len(frame_records), elapsed, len(track_colors), n_ball)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fps": fps,
        "frame_w": fw, "frame_h": fh,
        "duration": round(len(frames) / fps, 2),
        "team_colors": TEAM_COLORS,
        "frames": frame_records,
    }


def main() -> None:
    tracks = run()
    out = settings.tracks_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(tracks, f, separators=(",", ":"), default=str)
    size_mb = out.stat().st_size / 1e6
    print(f"\n✓ Tracks cached → {out} ({size_mb:.1f} MB, {len(tracks['frames'])} frames)")
    print("  Run: make run")


if __name__ == "__main__":
    main()
