"""
Broadcast clock: replays pre-extracted frames and audio windows at wall-clock speed,
publishing to the raw.frames and raw.audio bus topics.

This simulates a live broadcast ingest pipeline. At REPLAY_SPEED=1.0 the pipeline
processes data at real-time pace, creating latency pressure across all downstream stages.
"""
from __future__ import annotations
import asyncio
import logging
import time
from pathlib import Path

import numpy as np

from app.bus import bus, TOPIC_RAW_FRAMES, TOPIC_RAW_AUDIO
from app.config import settings
from app.ingest.media import load_frames, load_audio_windows, get_clip_duration
from app.schema import RawFrame, AudioWindow

log = logging.getLogger(__name__)

# Save numpy audio windows as .npy files so downstream can load asynchronously
_AUDIO_WINDOWS_DIR = settings.data_dir / "audio_windows"


def _prepare_audio_windows(windows: list[tuple[float, np.ndarray]]) -> list[tuple[float, Path]]:
    _AUDIO_WINDOWS_DIR.mkdir(exist_ok=True)
    paths = []
    for i, (clip_ts, samples) in enumerate(windows):
        p = _AUDIO_WINDOWS_DIR / f"window_{i:06d}.npy"
        if not p.exists():
            np.save(str(p), samples)
        paths.append((clip_ts, p))
    return paths


async def run_broadcast_clock(stop_event: asyncio.Event) -> None:
    """
    Main loop: emits RawFrame and AudioWindow messages at 1x wall-clock rate.
    Honors REPLAY_SPEED (e.g. 2.0 = double speed to accelerate demos).
    """
    log.info("loading media for broadcast clock …")
    frames = load_frames()
    audio_windows_raw = load_audio_windows()
    audio_windows = _prepare_audio_windows(audio_windows_raw)
    duration = get_clip_duration()

    frame_interval = settings.vision_sample_interval_secs / settings.replay_speed
    audio_interval = settings.audio_window_secs / settings.replay_speed

    log.info(
        "broadcast clock starting: %d frames (%.1fs apart), %d audio windows, %.0fs clip",
        len(frames), frame_interval, len(audio_windows), duration,
    )

    start_wall = time.monotonic()
    frame_idx = 0
    audio_idx = 0

    while not stop_event.is_set():
        now_wall = time.monotonic()
        elapsed_wall = now_wall - start_wall
        clip_ts = elapsed_wall * settings.replay_speed  # simulated clip position

        if clip_ts > duration:
            log.info("broadcast clock: reached end of clip (%.0fs), looping", duration)
            start_wall = now_wall
            clip_ts = 0.0
            frame_idx = 0
            audio_idx = 0

        # Emit the next frame if it's time
        if frame_idx < len(frames):
            next_frame_clip_ts = frame_idx * settings.vision_sample_interval_secs
            if clip_ts >= next_frame_clip_ts:
                await bus.publish(
                    TOPIC_RAW_FRAMES,
                    RawFrame(
                        clip_ts=next_frame_clip_ts,
                        frame_path=str(frames[frame_idx]),
                        frame_index=frame_idx,
                    ),
                )
                frame_idx += 1

        # Emit the next audio window if it's time
        if audio_idx < len(audio_windows):
            next_audio_clip_ts, audio_path = audio_windows[audio_idx]
            if clip_ts >= next_audio_clip_ts:
                await bus.publish(
                    TOPIC_RAW_AUDIO,
                    AudioWindow(
                        clip_ts=next_audio_clip_ts,
                        window_index=audio_idx,
                        duration_secs=settings.audio_window_secs,
                        samples_path=str(audio_path),
                    ),
                )
                audio_idx += 1

        await asyncio.sleep(0.05)  # 50ms tick — fine-grained enough for real-time feel
