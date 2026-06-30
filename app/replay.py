"""
Replay driver — streams a cached timeline to the dashboard, master-clocked by the
browser video.

The dashboard reports ``video.currentTime`` over the WebSocket (see ClockState). This
loop walks the pre-computed, clip_ts-sorted lanes and emits each item the instant the
video crosses its timestamp — so the crowd-noise bars spike exactly when the crowd in
the video roars, and event cards land on the play. Pausing the video stops the clock;
seeking or looping rewinds it, which clears the dashboard and re-streams cleanly.

No Claude calls happen here — all inference was done once by ``app/precompute.py``.
"""
from __future__ import annotations
import asyncio
import bisect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from app.config import settings

log = logging.getLogger(__name__)

# Lane name → outbound WebSocket message type (reuses the existing client handlers).
_LANES = [
    ("audio", "signal_audio"),
    ("vision", "signal_vision"),
    ("commentary", "signal_commentary"),
    ("events", "event"),
    ("insights", "insight"),
]


@dataclass
class ClockState:
    """Shared playback clock, updated by the WebSocket endpoint from the browser."""
    video_ts: float = -1.0  # < 0 until the video starts playing


# Live progress counters, surfaced by the metrics broadcaster during replay.
progress: dict[str, int] = {
    "events_total": 0,
    "audio_spikes_total": 0,
    "vision_reads_total": 0,
    "insights_total": 0,
}


def _reset_progress() -> None:
    for k in progress:
        progress[k] = 0


def load_timeline() -> dict:
    with open(settings.cache_path) as f:
        return json.load(f)


async def run_replay(
    stop_event: asyncio.Event,
    clock: ClockState,
    broadcast: Callable[[dict], Awaitable[None]],
) -> None:
    timeline = load_timeline()
    lanes = []
    for key, msg_type in _LANES:
        items = sorted(timeline.get(key, []), key=lambda d: d.get("clip_ts", 0.0))
        ts_index = [d.get("clip_ts", 0.0) for d in items]
        lanes.append({"msg_type": msg_type, "items": items, "ts": ts_index, "cursor": 0})

    log.info(
        "replay ready: %s (video is master clock)",
        ", ".join(f"{l['msg_type']}={len(l['items'])}" for l in lanes),
    )

    last_ts = -1.0
    while not stop_event.is_set():
        vt = clock.video_ts
        if vt < 0:
            await asyncio.sleep(0.05)  # video not playing yet — emit nothing
            continue

        # Backward jump (seek or loop) → clear the dashboard and re-stream from vt.
        if vt < last_ts - 0.3:
            for lane in lanes:
                lane["cursor"] = bisect.bisect_right(lane["ts"], vt)
            _reset_progress()
            await broadcast({"type": "reset", "ts": time.time()})
            log.debug("replay reset at %.1fs", vt)
        last_ts = vt

        for lane in lanes:
            items, cursor = lane["items"], lane["cursor"]
            while cursor < len(items) and items[cursor]["clip_ts"] <= vt:
                item = items[cursor]
                await broadcast({"type": lane["msg_type"], "data": item, "ts": time.time()})
                _tally(lane["msg_type"], item)
                cursor += 1
            lane["cursor"] = cursor

        await asyncio.sleep(0.05)


def _tally(msg_type: str, item: dict) -> None:
    if msg_type == "signal_vision":
        progress["vision_reads_total"] += 1
    elif msg_type == "signal_audio":
        if item.get("is_spike"):
            progress["audio_spikes_total"] += 1
    elif msg_type == "event":
        progress["events_total"] += 1
    elif msg_type == "insight":
        progress["insights_total"] += 1
