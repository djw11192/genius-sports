"""
Audio energy detector — pure NumPy hot path.

Computes a sliding window of RMS and peak energy across audio windows, then applies
z-score spike detection to identify crowd-noise spikes (the acoustic signal of scoring
events, big plays, turnovers). No ML required; runs in microseconds per window.

Signal published to: signal.audio
"""
from __future__ import annotations
import asyncio
import logging
from collections import deque

import numpy as np

from app.bus import bus, TOPIC_RAW_AUDIO, TOPIC_SIGNAL_AUDIO
from app.config import settings
from app.obs.metrics import metrics_registry
from app.schema import AudioSignal, AudioWindow

log = logging.getLogger(__name__)

# Rolling history depth for z-score baseline (seconds / window_size windows)
_HISTORY_SIZE = 60


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples ** 2)))


def _peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples)))


def _zscore(value: float, history: deque) -> float:
    if len(history) < 5:
        return 0.0
    arr = np.array(history)
    std = arr.std()
    if std < 1e-8:
        return 0.0
    return float((value - arr.mean()) / std)


async def run_audio_energy_detector(stop_event: asyncio.Event) -> None:
    rms_history: deque[float] = deque(maxlen=_HISTORY_SIZE)
    q = bus.subscribe(TOPIC_RAW_AUDIO)

    log.info("audio energy detector started")
    while not stop_event.is_set():
        try:
            window: AudioWindow = await asyncio.wait_for(q.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        try:
            samples = np.load(window.samples_path, allow_pickle=False)
        except Exception as exc:
            log.warning("failed to load audio window %s: %s", window.samples_path, exc)
            continue

        rms_val = _rms(samples)
        peak_val = _peak(samples)
        z = _zscore(rms_val, rms_history)
        rms_history.append(rms_val)

        is_spike = z >= settings.audio_spike_zscore
        # Confidence: sigmoid-like mapping of z-score → [0, 1]
        conf = float(min(1.0, max(0.0, (z - settings.audio_spike_zscore + 1) / 3.0))) if is_spike else 0.0

        signal = AudioSignal(
            clip_ts=window.clip_ts,
            rms=round(rms_val, 6),
            peak=round(peak_val, 6),
            zscore=round(z, 3),
            is_spike=is_spike,
            confidence=round(conf, 3),
        )
        await bus.publish(TOPIC_SIGNAL_AUDIO, signal)
        metrics_registry.record_audio_signal(signal)

        if is_spike:
            log.debug("audio spike at %.1fs: z=%.2f conf=%.2f", window.clip_ts, z, conf)

        q.task_done()
