"""
Record pass — run the real pipeline once and cache a deterministic replay timeline.

This is the ONLY step that spends Claude tokens. It drives the same async bus +
signal workers + fusion engine + insight generator used at runtime, but instead of
pacing to a wall clock it feeds every frame/audio window as fast as the consumers
accept them, and a recorder task captures every emitted signal/event/insight.

The result is written to ``data/cache/timeline.json``: sorted-by-clip_ts lists that
``app/replay.py`` streams back, master-clocked by the dashboard video — so demos are
perfectly synced to playback and cost zero tokens.

Run with:  make cache   (or:  python -m app.precompute)
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
from datetime import datetime, timezone

from app.bus import (
    bus,
    TOPIC_RAW_FRAMES,
    TOPIC_RAW_AUDIO,
    TOPIC_SIGNAL_AUDIO,
    TOPIC_SIGNAL_VISION,
    TOPIC_SIGNAL_COMMENTARY,
    TOPIC_EVENTS_FUSED,
    TOPIC_INSIGHTS,
)
from app.config import settings
from app.ingest.clock import _prepare_audio_windows
from app.ingest.media import load_frames, load_audio_windows, get_clip_duration
from app.obs.metrics import metrics_registry
from app.schema import RawFrame, AudioWindow, CommentarySignal

log = logging.getLogger(__name__)


async def _drain(q: asyncio.Queue, sink: list, stop: asyncio.Event) -> None:
    """Append every message on a topic (as a JSON-safe dict) to ``sink``."""
    while not stop.is_set():
        try:
            msg = await asyncio.wait_for(q.get(), timeout=0.25)
        except asyncio.TimeoutError:
            continue
        try:
            data = msg.model_dump(mode="json") if hasattr(msg, "model_dump") else dict(msg)
            sink.append(data)
        finally:
            try:
                q.task_done()
            except Exception:
                pass


async def _publish_commentary() -> None:
    """Transcribe the clip once (in a thread) and publish each segment to the bus."""
    try:
        from app.signals.commentary import transcribe_clip, _WHISPER_AVAILABLE
    except Exception as exc:
        log.warning("commentary import failed (%s) — lane disabled", exc)
        return
    if not _WHISPER_AVAILABLE:
        log.warning("commentary disabled (faster-whisper not installed; run: uv sync --extra asr)")
        return
    try:
        loop = asyncio.get_running_loop()
        segments = await loop.run_in_executor(None, transcribe_clip)
    except Exception as exc:
        log.warning("commentary transcription failed (%s) — lane disabled", exc)
        return
    for clip_ts, text, excitement, keywords in segments:
        await bus.publish(
            TOPIC_SIGNAL_COMMENTARY,
            CommentarySignal(
                clip_ts=clip_ts, text=text, excitement_score=excitement,
                keywords=keywords, confidence=excitement, mock=False,
            ),
        )


async def record() -> dict:
    if not (settings.clip_path.exists() and settings.frames_dir.exists()):
        raise RuntimeError("Media not prepared. Run: make fetch")

    if not settings.has_api_key:
        log.warning(
            "No ANTHROPIC_API_KEY set — recording a MOCK timeline. "
            "Set the key to capture real Claude vision + insights."
        )

    frames = load_frames()
    audio_windows = _prepare_audio_windows(load_audio_windows())
    duration = get_clip_duration()
    n_frames, n_audio = len(frames), len(audio_windows)
    interval = settings.vision_sample_interval_secs

    log.info("recording timeline: %d frames, %d audio windows, %.0fs clip", n_frames, n_audio, duration)

    # Recorder subscribes BEFORE any producer runs so nothing is missed.
    sinks: dict[str, list] = {k: [] for k in ("audio", "vision", "commentary", "events", "insights")}
    q_audio = bus.subscribe(TOPIC_SIGNAL_AUDIO)
    q_vision = bus.subscribe(TOPIC_SIGNAL_VISION)
    q_comm = bus.subscribe(TOPIC_SIGNAL_COMMENTARY)
    q_events = bus.subscribe(TOPIC_EVENTS_FUSED)
    q_insights = bus.subscribe(TOPIC_INSIGHTS)

    from app.signals.audio_energy import run_audio_energy_detector
    from app.signals.vision import run_vision_analyzer
    from app.fusion.engine import run_fusion_engine
    from app.insights.generator import run_insight_generator

    # Commentary (whole-clip ASR) is not a streaming worker here — we transcribe up
    # front and pre-publish so fusion can corroborate events with real commentary.

    stop = asyncio.Event()
    workers = [
        asyncio.create_task(run_audio_energy_detector(stop), name="audio"),
        asyncio.create_task(run_vision_analyzer(stop), name="vision"),
        asyncio.create_task(run_fusion_engine(stop), name="fusion"),
        asyncio.create_task(run_insight_generator(stop), name="insights"),
    ]
    recorders = [
        asyncio.create_task(_drain(q_audio, sinks["audio"], stop)),
        asyncio.create_task(_drain(q_vision, sinks["vision"], stop)),
        asyncio.create_task(_drain(q_comm, sinks["commentary"], stop)),
        asyncio.create_task(_drain(q_events, sinks["events"], stop)),
        asyncio.create_task(_drain(q_insights, sinks["insights"], stop)),
    ]

    # Let workers reach their bus.subscribe() calls before we feed them.
    await asyncio.sleep(0.3)

    # Transcribe the full clip once and pre-publish real commentary (so it's on the
    # bus before fusion processes the vision anchors). Disabled if whisper is missing.
    await _publish_commentary()

    # Feed every raw frame + audio window up front (in order, so the audio
    # z-score baseline and vision score-delta tracking build correctly).
    for i, fp in enumerate(frames):
        await bus.publish(
            TOPIC_RAW_FRAMES,
            RawFrame(clip_ts=i * interval, frame_path=str(fp), frame_index=i),
        )
    for j, (clip_ts, path) in enumerate(audio_windows):
        await bus.publish(
            TOPIC_RAW_AUDIO,
            AudioWindow(
                clip_ts=clip_ts,
                window_index=j,
                duration_secs=settings.audio_window_secs,
                samples_path=str(path),
            ),
        )

    # Wait until all frames/windows are processed and downstream goes quiet.
    deadline = time.monotonic() + 600  # hard cap: 10 min
    idle_since: float | None = None
    last_counts = (0, 0, 0)
    while time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        counts = (len(sinks["vision"]), len(sinks["audio"]), len(sinks["insights"]))
        depths = bus.topic_depths()
        in_flight = sum(
            depths.get(t, 0)
            for t in (TOPIC_RAW_FRAMES, TOPIC_RAW_AUDIO, TOPIC_SIGNAL_AUDIO,
                      TOPIC_SIGNAL_VISION, TOPIC_SIGNAL_COMMENTARY, TOPIC_EVENTS_FUSED, TOPIC_INSIGHTS)
        )
        frames_done = len(sinks["vision"]) >= n_frames
        audio_done = len(sinks["audio"]) >= n_audio
        quiet = frames_done and audio_done and in_flight == 0 and counts == last_counts
        if quiet:
            if idle_since is None:
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= 1.5:
                break  # stable for 1.5s → done
        else:
            idle_since = None
        last_counts = counts
        log.info(
            "  … vision %d/%d  audio %d/%d  events %d  insights %d  (in-flight %d)",
            len(sinks["vision"]), n_frames, len(sinks["audio"]), n_audio,
            len(sinks["events"]), len(sinks["insights"]), in_flight,
        )

    stop.set()
    await asyncio.gather(*workers, *recorders, return_exceptions=True)

    # Attach each insight's clip_ts from its originating event.
    event_ts = {e["event_id"]: e["clip_ts"] for e in sinks["events"]}
    for ins in sinks["insights"]:
        ins["clip_ts"] = event_ts.get(ins.get("event_id"), 0.0)

    for key in sinks:
        sinks[key].sort(key=lambda d: d.get("clip_ts", 0.0))

    timeline = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "clip_url": settings.clip_url,
        "clip_start_secs": settings.clip_start_secs,
        "duration": duration,
        "mock": not settings.has_api_key,
        "metrics": metrics_registry.snapshot(),
        **sinks,
    }
    return timeline


async def main() -> None:
    timeline = await record()
    out = settings.cache_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(timeline, f, indent=2, default=str)
    log.info(
        "✓ wrote %s — %d audio, %d vision, %d events, %d insights",
        out, len(timeline["audio"]), len(timeline["vision"]),
        len(timeline["events"]), len(timeline["insights"]),
    )
    print(f"\n✓ Timeline cached → {out}\n  Now run: make run  (zero-token, video-synced demo)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(main())
