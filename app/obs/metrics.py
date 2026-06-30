"""Observability metrics registry — latency, throughput, confidence, signal health."""
from __future__ import annotations
import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.schema import AudioSignal, FusedEvent, VisionSignal

_LATENCY_WINDOW = 100  # rolling window for percentile computation


class MetricsRegistry:
    def __init__(self):
        self.events_total = 0
        self.events_auto = 0
        self.events_review = 0
        self.events_rejected = 0
        self.audio_spikes_total = 0
        self.vision_reads_total = 0
        self.insights_total = 0

        self._latencies_ms: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        self._vision_latencies_ms: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        self._confidences: deque[float] = deque(maxlen=_LATENCY_WINDOW)

        self.audio_ok = True
        self.vision_ok = True
        self.commentary_ok = True
        self.mock_mode = False

    def record_audio_signal(self, sig: "AudioSignal") -> None:
        if sig.is_spike:
            self.audio_spikes_total += 1

    def record_vision_signal(self, sig: "VisionSignal", latency_ms: float) -> None:
        self.vision_reads_total += 1
        self._vision_latencies_ms.append(latency_ms)
        if sig.mock:
            self.mock_mode = True

    def record_event(self, event: "FusedEvent") -> None:
        self.events_total += 1
        self._confidences.append(event.confidence)
        detect_latency_ms = (time.time() - event.wall_ts) * 1000 + 50  # approximate
        self._latencies_ms.append(detect_latency_ms)
        if event.auto_accepted:
            self.events_auto += 1
        if event.needs_review:
            self.events_review += 1

    def record_rejection(self) -> None:
        self.events_rejected += 1

    def record_insight(self) -> None:
        self.insights_total += 1

    def set_signal_health(self, audio: bool, vision: bool, commentary: bool) -> None:
        self.audio_ok = audio
        self.vision_ok = vision
        self.commentary_ok = commentary

    def _percentile(self, data: deque, p: float) -> float:
        if not data:
            return 0.0
        import numpy as np
        return float(np.percentile(list(data), p))

    def snapshot(self) -> dict:
        return {
            "events_total": self.events_total,
            "events_auto": self.events_auto,
            "events_review": self.events_review,
            "events_rejected": self.events_rejected,
            "audio_spikes_total": self.audio_spikes_total,
            "vision_reads_total": self.vision_reads_total,
            "insights_total": self.insights_total,
            "latency_p50_ms": round(self._percentile(self._latencies_ms, 50), 1),
            "latency_p95_ms": round(self._percentile(self._latencies_ms, 95), 1),
            "vision_latency_p50_ms": round(self._percentile(self._vision_latencies_ms, 50), 1),
            "confidence_mean": round(
                sum(self._confidences) / len(self._confidences) if self._confidences else 0.0, 3
            ),
            "health": {
                "audio_ok": self.audio_ok,
                "vision_ok": self.vision_ok,
                "commentary_ok": self.commentary_ok,
                "mock_mode": self.mock_mode,
                "degraded": not (self.audio_ok and self.vision_ok and self.commentary_ok),
            },
        }


metrics_registry = MetricsRegistry()
