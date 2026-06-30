"""Load pre-extracted frames and audio windows from disk."""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import settings

log = logging.getLogger(__name__)


def load_frames() -> list[Path]:
    """Return sorted list of extracted frame paths."""
    frames_dir = settings.frames_dir
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No frames found in {frames_dir}. Run: make fetch")
    return frames


def load_audio_windows() -> list[tuple[float, np.ndarray]]:
    """
    Load audio, split into windows of AUDIO_WINDOW_SECS.
    Returns list of (clip_ts_seconds, samples_array).

    Prefers the crowd-isolated track (stereo side channel) so the energy detector
    reacts to crowd swells rather than the commentary mix; falls back to the full mix.
    """
    audio_path = settings.audio_crowd_path if settings.audio_crowd_path.exists() else settings.audio_path
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found at {audio_path}. Run: make fetch")
    log.info("audio-energy source: %s", audio_path.name)

    data, samplerate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    window_samples = int(settings.audio_window_secs * samplerate)

    windows = []
    for i in range(0, len(data) - window_samples, window_samples):
        clip_ts = i / samplerate
        window = data[i : i + window_samples]
        windows.append((clip_ts, window))

    log.info("loaded %d audio windows (%.1fs each) from %s", len(windows), settings.audio_window_secs, audio_path)
    return windows


def get_clip_duration() -> float:
    """Return total clip duration in seconds from audio file."""
    audio_path = settings.audio_path
    if not audio_path.exists():
        return float(settings.clip_duration_secs or 120)
    data, sr = sf.read(str(audio_path), dtype="float32")
    return len(data) / sr
