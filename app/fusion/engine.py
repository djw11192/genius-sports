"""
Fusion engine — temporal alignment and confidence-weighted event detection.

Collects signals from audio, vision, and commentary within a time window and combines
them into a calibrated confidence score using a weighted logistic combination. Score
changes (vision) are the strongest anchor; audio spikes and commentary excitement
corroborate type and magnitude.

Confidence model:
  conf = w_vision * c_vision + w_audio * c_audio + w_commentary * c_commentary
  Normalized to [0, 1]. Score-change anchors receive a +bonus for each point scored.

Thresholds (from config):
  conf >= CONF_THRESHOLD_AUTO     → auto-accepted event
  conf >= CONF_THRESHOLD_REVIEW   → routed to HITL review queue
  conf <  CONF_THRESHOLD_REVIEW   → discarded

Events published to: events.fused
"""
from __future__ import annotations
import asyncio
import logging
import time
import uuid
from collections import deque

from app.bus import bus, TOPIC_SIGNAL_AUDIO, TOPIC_SIGNAL_VISION, TOPIC_SIGNAL_COMMENTARY, TOPIC_EVENTS_FUSED
from app.config import settings
from app.obs.metrics import metrics_registry
from app.schema import (
    AudioSignal, CommentarySignal, EventType, FusedEvent, Team, VisionSignal,
)

log = logging.getLogger(__name__)

# Time window in seconds: signals within this range are candidates for fusion
_FUSION_WINDOW_SECS = 5.0

# Weights for confidence combination (must sum to 1.0)
_W_VISION = 0.55
_W_AUDIO = 0.25
_W_COMMENTARY = 0.20

# Bonus confidence per point scored (score delta)
_SCORE_DELTA_BONUS = 0.08

# Dedup: suppress another event of the same type within this many seconds
_DEDUP_WINDOW_SECS = 8.0

# Scoring events must be corroborated by an actual scoreboard change.
_SCORING_TYPES = {
    EventType.MADE_TWO, EventType.MADE_THREE, EventType.DUNK, EventType.FREE_THROW,
}


def _combine_confidence(
    vision: VisionSignal | None,
    audio: AudioSignal | None,
    commentary: CommentarySignal | None,
) -> float:
    cv = vision.confidence if vision else 0.0
    ca = audio.confidence if audio and audio.is_spike else 0.0
    cc = commentary.confidence if commentary else 0.0

    combined = _W_VISION * cv + _W_AUDIO * ca + _W_COMMENTARY * cc

    # Bonus for detected score change (strong anchor signal)
    if vision and vision.scoreboard.score_changed:
        combined += _SCORE_DELTA_BONUS * min(vision.scoreboard.score_delta, 3)

    return round(min(1.0, combined), 3)


class FusionEngine:
    def __init__(self):
        self._pending_audio: deque[AudioSignal] = deque(maxlen=50)
        self._pending_vision: deque[VisionSignal] = deque(maxlen=50)
        self._pending_commentary: deque[CommentarySignal] = deque(maxlen=50)
        self._recent_events: deque[tuple[float, EventType]] = deque(maxlen=20)

    def _is_duplicate(self, event_type: EventType, clip_ts: float) -> bool:
        for ts, et in self._recent_events:
            if et == event_type and abs(clip_ts - ts) < _DEDUP_WINDOW_SECS:
                return True
        return False

    def _find_nearby(self, clip_ts: float, signals: deque) -> object | None:
        candidates = [s for s in signals if abs(s.clip_ts - clip_ts) <= _FUSION_WINDOW_SECS]
        if not candidates:
            return None
        return min(candidates, key=lambda s: abs(s.clip_ts - clip_ts))

    def ingest_audio(self, sig: AudioSignal) -> None:
        if sig.is_spike:
            self._pending_audio.append(sig)

    def ingest_vision(self, sig: VisionSignal) -> None:
        self._pending_vision.append(sig)

    def ingest_commentary(self, sig: CommentarySignal) -> None:
        if sig.confidence > 0.1:
            self._pending_commentary.append(sig)

    def _resolve_event_type(self, anchor: VisionSignal) -> EventType | None:
        """
        Decide the event type, or None to suppress. Score change is authoritative for
        scoring plays; otherwise only non-scoring actions are allowed through.
        """
        sb = anchor.scoreboard
        if sb.score_changed:
            delta = sb.score_delta
            if delta == 1:
                return EventType.FREE_THROW
            if delta >= 3:
                return EventType.MADE_THREE
            # delta == 2: trust a dunk read, else a regular two
            return EventType.DUNK if anchor.action == EventType.DUNK else EventType.MADE_TWO

        # No score change → a "made shot" read can't be trusted; suppress it.
        if anchor.action in _SCORING_TYPES or anchor.action == EventType.UNKNOWN:
            return None
        return anchor.action  # FOUL / TURNOVER / TIMEOUT / OUT_OF_BOUNDS / REBOUND / STEAL

    def try_fuse(self, anchor: VisionSignal) -> FusedEvent | None:
        """
        Attempt to fuse signals anchored on a vision read.

        Scoring events (made shots / free throws) are anchored on an actual SCOREBOARD
        CHANGE — the authoritative signal — not on the vision action word. This suppresses
        false positives (e.g. a shooting foul mis-read as a dunk) and derives the correct
        type from the score delta (+1 free throw, +2 two, +3 three). Non-scoring events
        (foul, turnover, out-of-bounds, rebound, steal, timeout) come from the vision action.
        Returns a FusedEvent if confidence meets at least the review threshold.
        """
        clip_ts = anchor.clip_ts
        event_type = self._resolve_event_type(anchor)
        if event_type is None:
            return None

        audio_sig = self._find_nearby(clip_ts, self._pending_audio)
        commentary_sig = self._find_nearby(clip_ts, self._pending_commentary)

        conf = _combine_confidence(anchor, audio_sig, commentary_sig)

        if conf < settings.conf_threshold_review:
            return None

        # Dedup
        if self._is_duplicate(event_type, clip_ts):
            log.debug("dedup suppressed %s at %.1fs", event_type, clip_ts)
            return None

        auto = conf >= settings.conf_threshold_auto
        needs_review = not auto

        event = FusedEvent(
            event_id=str(uuid.uuid4())[:8],
            event_type=event_type,
            team=anchor.team,
            clip_ts=clip_ts,
            confidence=conf,
            audio_evidence=audio_sig,
            vision_evidence=anchor,
            commentary_evidence=commentary_sig,
            auto_accepted=auto,
            needs_review=needs_review,
            scoreboard=anchor.scoreboard,
        )
        self._recent_events.append((clip_ts, event_type))
        return event


async def run_fusion_engine(stop_event: asyncio.Event) -> None:
    engine = FusionEngine()
    q_audio = bus.subscribe(TOPIC_SIGNAL_AUDIO)
    q_vision = bus.subscribe(TOPIC_SIGNAL_VISION)
    q_commentary = bus.subscribe(TOPIC_SIGNAL_COMMENTARY)

    log.info("fusion engine started")

    async def drain_audio():
        while not stop_event.is_set():
            try:
                sig: AudioSignal = await asyncio.wait_for(q_audio.get(), timeout=0.5)
                engine.ingest_audio(sig)
                q_audio.task_done()
            except asyncio.TimeoutError:
                pass

    async def drain_commentary():
        while not stop_event.is_set():
            try:
                sig: CommentarySignal = await asyncio.wait_for(q_commentary.get(), timeout=0.5)
                engine.ingest_commentary(sig)
                q_commentary.task_done()
            except asyncio.TimeoutError:
                pass

    # Audio and commentary drain concurrently; vision drives fusion
    asyncio.create_task(drain_audio())
    asyncio.create_task(drain_commentary())

    while not stop_event.is_set():
        try:
            vision_sig: VisionSignal = await asyncio.wait_for(q_vision.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        engine.ingest_vision(vision_sig)
        event = engine.try_fuse(vision_sig)

        if event:
            await bus.publish(TOPIC_EVENTS_FUSED, event)
            metrics_registry.record_event(event)
            log.info(
                "EVENT %s | %s %s | conf=%.2f | %s | @%.1fs",
                event.event_id,
                event.event_type.value,
                event.team.value,
                event.confidence,
                "AUTO" if event.auto_accepted else "REVIEW",
                event.clip_ts,
            )

        q_vision.task_done()
