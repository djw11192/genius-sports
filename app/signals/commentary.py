"""
Commentary ASR + excitement scorer.

Transcribes the FULL clip once with faster-whisper (segment-level timestamps), then
scores each segment for excitement via keyword matching. One CommentarySignal is
published per segment at its real clip_ts, so the dashboard lane reflects what is
actually being said in the video — and stays in sync with playback.

If faster-whisper is not installed (or transcription fails), no commentary is emitted
and the dashboard lane stays empty — we surface real commentary or none at all.

Signal published to: signal.commentary
"""
from __future__ import annotations
import asyncio
import logging
import time

from app.bus import bus, TOPIC_SIGNAL_COMMENTARY
from app.config import settings
from app.schema import CommentarySignal

log = logging.getLogger(__name__)

_WHISPER_AVAILABLE = False
try:
    from faster_whisper import WhisperModel  # type: ignore
    _WHISPER_AVAILABLE = True
except ImportError:
    pass

_EXCITEMENT_KEYWORDS: dict[str, float] = {
    "three": 0.7, "three pointer": 0.8, "from downtown": 0.9, "deep three": 0.85,
    "and one": 0.85, "and-one": 0.85,
    "dunk": 0.8, "dunks it": 0.9, "slams it": 0.85, "throws it down": 0.8,
    "oh my": 0.7, "wow": 0.6, "unbelievable": 0.75, "incredible": 0.75,
    "buzzer": 0.95, "at the buzzer": 0.95,
    "timeout": 0.4, "foul": 0.3, "flagrant": 0.5,
    "turnover": 0.3, "steal": 0.5, "block": 0.5, "blocked": 0.5,
    "rebound": 0.4, "out of bounds": 0.35,
    "scores": 0.5, "basket": 0.4, "good": 0.3,
}

_whisper_model = None


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
        log.info("whisper model loaded (%s/cpu)", settings.whisper_model)
    return _whisper_model


def _score_text(text: str) -> tuple[float, list[str]]:
    text_lower = text.lower()
    matched: list[str] = []
    total = 0.0
    for kw, score in _EXCITEMENT_KEYWORDS.items():
        if kw in text_lower:
            matched.append(kw)
            total = max(total, score)
    return round(total, 3), matched


def transcribe_clip() -> list[tuple[float, str, float, list[str]]]:
    """
    Transcribe the full clip once. Returns a list of
    (clip_ts, text, excitement_score, keywords) ordered by time.
    """
    model = _get_whisper_model()
    segments, info = model.transcribe(str(settings.audio_path), beam_size=1, language="en")
    out: list[tuple[float, str, float, list[str]]] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        excitement, keywords = _score_text(text)
        out.append((float(seg.start), text, excitement, keywords))
    log.info("commentary ASR: %d segments transcribed", len(out))
    return out


async def run_commentary_analyzer(stop_event: asyncio.Event) -> None:
    if not _WHISPER_AVAILABLE:
        log.warning("COMMENTARY: faster-whisper not installed — commentary lane disabled. "
                    "Install with: uv sync --extra asr")
        return

    log.info("commentary ASR started (whole-clip transcription)")
    try:
        loop = asyncio.get_running_loop()
        segments = await loop.run_in_executor(None, transcribe_clip)
    except Exception as exc:
        log.warning("COMMENTARY: transcription failed (%s) — lane disabled", exc)
        return

    for clip_ts, text, excitement, keywords in segments:
        if stop_event.is_set():
            break
        signal = CommentarySignal(
            clip_ts=clip_ts,
            text=text,
            excitement_score=excitement,
            keywords=keywords,
            confidence=excitement,  # the words themselves are the evidence
            mock=False,
        )
        await bus.publish(TOPIC_SIGNAL_COMMENTARY, signal)
        log.debug("commentary @%.1fs: %r exc=%.2f", clip_ts, text[:60], excitement)

    # Idle until shutdown — all commentary has been published.
    while not stop_event.is_set():
        await asyncio.sleep(0.5)
