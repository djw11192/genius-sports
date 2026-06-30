"""
FastAPI server — REST API + WebSocket broadcast + pipeline orchestration.

WebSocket clients receive a stream of JSON messages:
  { type: "signal_audio", ... }
  { type: "signal_vision", ... }
  { type: "event", ... }
  { type: "insight", ... }
  { type: "review_item", ... }
  { type: "metrics", ... }   (every 2 seconds)

REST endpoints:
  GET  /api/status          — pipeline health and metrics snapshot
  GET  /api/events          — recent fused events
  GET  /api/review          — pending review items
  POST /api/review/{id}     — submit human decision (confirm/reject)
  GET  /api/clip/info       — clip metadata
  POST /api/pipeline/start  — start/restart the pipeline
  POST /api/pipeline/stop   — stop the pipeline
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.bus import bus, TOPIC_SIGNAL_AUDIO, TOPIC_SIGNAL_VISION, TOPIC_EVENTS_FUSED, TOPIC_INSIGHTS
from app.config import settings
from app.hitl.review import review_queue
from app.obs.metrics import metrics_registry
from app.replay import ClockState, run_replay, progress as replay_progress
from app.schema import ReviewDecision

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(title="CourtVision", version="0.1.0")

# --- Static files ---
_WEB_DIR = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(_WEB_DIR / "index.html"))


# --- Pipeline lifecycle ---

_pipeline_tasks: list[asyncio.Task] = []
_stop_event = asyncio.Event()
_pipeline_running = False
_recent_events: list[dict] = []
_recent_insights: list[dict] = []
_MAX_RECENT = 50

# Replay state: the browser video is the master clock (see app/replay.py).
clock_state = ClockState()
_replay_mode = False
_cached_metrics: dict = {}


def _replay_ready() -> bool:
    """Cached timeline + the video file is all we need for the zero-token demo."""
    return settings.replay_from_cache and settings.cache_path.exists() and settings.clip_path.exists()


def _live_ready() -> bool:
    return settings.data_dir.exists() and settings.clip_path.exists() and settings.frames_dir.exists()


def _pipeline_ready() -> bool:
    return _replay_ready() or _live_ready()


async def _start_pipeline():
    global _pipeline_tasks, _stop_event, _pipeline_running, _replay_mode, _cached_metrics

    if _pipeline_running:
        return

    if not _pipeline_ready():
        raise RuntimeError("Media not prepared. Run: make fetch")

    _stop_event = asyncio.Event()

    if _replay_ready():
        # Zero-token demo: stream the cached timeline, master-clocked by the video.
        _replay_mode = True
        try:
            with open(settings.cache_path) as f:
                _cache = json.load(f)
            _cached_metrics = _cache.get("metrics", {})
            _cached_metrics["mock_mode"] = bool(_cache.get("mock", False))
        except Exception as exc:
            log.warning("could not load cached metrics: %s", exc)
            _cached_metrics = {}
        clock_state.video_ts = -1.0
        _pipeline_tasks = [
            asyncio.create_task(run_replay(_stop_event, clock_state, _broadcast), name="replay"),
            asyncio.create_task(_metrics_broadcaster(_stop_event), name="metrics"),
        ]
        _pipeline_running = True
        log.info("replay pipeline started (cached timeline, video is master clock)")
        return

    # Live pipeline (no cache) — graceful fallback, server-driven broadcast clock.
    _replay_mode = False
    from app.ingest.clock import run_broadcast_clock
    from app.signals.audio_energy import run_audio_energy_detector
    from app.signals.vision import run_vision_analyzer
    from app.signals.commentary import run_commentary_analyzer
    from app.fusion.engine import run_fusion_engine
    from app.insights.generator import run_insight_generator
    from app.hitl.review import run_review_router

    _pipeline_tasks = [
        asyncio.create_task(run_broadcast_clock(_stop_event), name="clock"),
        asyncio.create_task(run_audio_energy_detector(_stop_event), name="audio"),
        asyncio.create_task(run_vision_analyzer(_stop_event), name="vision"),
        asyncio.create_task(run_commentary_analyzer(_stop_event), name="commentary"),
        asyncio.create_task(run_fusion_engine(_stop_event), name="fusion"),
        asyncio.create_task(run_insight_generator(_stop_event), name="insights"),
        asyncio.create_task(run_review_router(_stop_event), name="hitl"),
        asyncio.create_task(_ws_fan_out(_stop_event), name="ws_fanout"),
        asyncio.create_task(_metrics_broadcaster(_stop_event), name="metrics"),
    ]
    _pipeline_running = True
    log.info("live pipeline started (%d tasks)", len(_pipeline_tasks))


async def _stop_pipeline():
    global _pipeline_running
    _stop_event.set()
    await asyncio.gather(*_pipeline_tasks, return_exceptions=True)
    _pipeline_tasks.clear()
    _pipeline_running = False
    log.info("pipeline stopped")


@app.on_event("startup")
async def startup():
    if _pipeline_ready():
        await _start_pipeline()
    else:
        log.warning("Media not found — skipping auto-start. Run 'make fetch' then POST /api/pipeline/start")


@app.on_event("shutdown")
async def shutdown():
    if _pipeline_running:
        await _stop_pipeline()


# --- WebSocket broadcast ---

_ws_clients: set[WebSocket] = set()


async def _broadcast(msg: dict) -> None:
    dead = set()
    payload = json.dumps(msg)
    for ws in list(_ws_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    _ws_clients.difference_update(dead)


async def _ws_fan_out(stop_event: asyncio.Event) -> None:
    """Subscribe to all bus topics and fan out to WebSocket clients."""
    q_audio = bus.subscribe(TOPIC_SIGNAL_AUDIO)
    q_vision = bus.subscribe(TOPIC_SIGNAL_VISION)
    q_events = bus.subscribe(TOPIC_EVENTS_FUSED)
    q_insights = bus.subscribe(TOPIC_INSIGHTS)

    async def drain(q: asyncio.Queue, msg_type: str, transform=None):
        while not stop_event.is_set():
            try:
                msg = await asyncio.wait_for(q.get(), timeout=0.5)
                try:
                    # mode='json' ensures enums/special types are JSON-safe
                    data = msg.model_dump(mode="json") if hasattr(msg, "model_dump") else dict(msg)
                    if transform:
                        data = transform(data)
                    await _broadcast({"type": msg_type, "data": data, "ts": time.time()})
                    if msg_type == "event":
                        _recent_events.insert(0, data)
                        del _recent_events[_MAX_RECENT:]
                        _persist_event(data)
                    elif msg_type == "insight":
                        _recent_insights.insert(0, data)
                        del _recent_insights[_MAX_RECENT:]
                except Exception as exc:
                    log.warning("drain[%s] error (skipping message): %s", msg_type, exc)
                finally:
                    try:
                        q.task_done()
                    except Exception:
                        pass
            except asyncio.TimeoutError:
                pass

    await asyncio.gather(
        drain(q_audio, "signal_audio"),
        drain(q_vision, "signal_vision"),
        drain(q_events, "event"),
        drain(q_insights, "insight"),
        return_exceptions=True,
    )


def _metrics_snapshot() -> dict:
    """Metrics snapshot — cached latencies + live replay progress, or live registry."""
    if _replay_mode:
        snap = dict(_cached_metrics)
        snap.update(replay_progress)  # counts grow as the video plays
        # Cache implies a completed real (or mock) run — not degraded at demo time.
        mock = bool(_cached_metrics.get("mock_mode", False))
        snap["health"] = {**snap.get("health", {}), "degraded": False, "mock_mode": mock}
        snap["mock_mode"] = mock
    else:
        snap = metrics_registry.snapshot()
        snap["mock_mode"] = not settings.has_api_key
    snap["pipeline_running"] = _pipeline_running
    snap["replay_speed"] = settings.replay_speed
    return snap


async def _metrics_broadcaster(stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        await _broadcast({"type": "metrics", "data": _metrics_snapshot(), "ts": time.time()})
        await asyncio.sleep(2.0)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    log.info("WS client connected (total=%d)", len(_ws_clients))
    try:
        # Send current state immediately on connect
        await websocket.send_text(json.dumps({
            "type": "metrics",
            "data": _metrics_snapshot(),
            "ts": time.time(),
        }))
        await websocket.send_text(json.dumps({
            "type": "recent_events",
            "data": _recent_events[:20],
            "ts": time.time(),
        }))
        # Hold the connection open. In replay mode the browser pushes the video
        # clock ({"type":"clock","t":<secs>}); everything else is server → client.
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "ping", "ts": time.time()}))
                continue
            try:
                inbound = json.loads(raw)
                if inbound.get("type") == "clock":
                    clock_state.video_ts = float(inbound.get("t", -1.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(websocket)
        log.info("WS client disconnected (total=%d)", len(_ws_clients))


# --- REST API ---

@app.get("/api/status")
async def get_status():
    return {
        "pipeline_running": _pipeline_running,
        "pipeline_ready": _pipeline_ready(),
        "mock_mode": not settings.has_api_key,
        "replay_speed": settings.replay_speed,
        "metrics": metrics_registry.snapshot(),
    }


@app.get("/api/events")
async def get_events():
    return {"events": _recent_events[:_MAX_RECENT]}


@app.get("/api/insights")
async def get_insights():
    return {"insights": _recent_insights[:_MAX_RECENT]}


@app.get("/api/review")
async def get_review():
    items = await review_queue.pending_items()
    return {"items": [i.model_dump() for i in items]}


@app.post("/api/review/{event_id}")
async def post_review(event_id: str, body: dict):
    decision_str = body.get("decision", "")
    try:
        decision = ReviewDecision(decision_str)
    except ValueError:
        raise HTTPException(400, f"decision must be 'confirmed' or 'rejected', got: {decision_str!r}")

    item = await review_queue.decide(event_id, decision)
    if not item:
        raise HTTPException(404, f"review item {event_id!r} not found")
    return {"status": "ok", "event_id": event_id, "decision": decision_str}


@app.get("/api/clip/video")
async def get_clip_video():
    if not settings.clip_path.exists():
        raise HTTPException(404, "Clip not found. Run: make fetch")
    return FileResponse(str(settings.clip_path), media_type="video/mp4")


@app.get("/defense")
async def defense_page():
    return FileResponse(str(_WEB_DIR / "defense.html"))


@app.get("/api/defense/data")
async def get_defense_data():
    if not settings.defense_path.exists():
        raise HTTPException(404, "Defense analytics not found. Run: make defense")
    return FileResponse(str(settings.defense_path), media_type="application/json")


@app.get("/api/defense/video")
async def get_defense_video():
    # prefer the transcoded H.264 concat; fall back to the raw single clip
    for name in ("3x3.mp4", "3x3_raw.mp4"):
        clip = settings.data_dir / name
        if clip.exists():
            return FileResponse(str(clip), media_type="video/mp4",
                                headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    raise HTTPException(404, "3x3 clip not found.")


@app.get("/api/clip/tracks")
async def get_clip_tracks():
    if not settings.tracks_path.exists():
        raise HTTPException(404, "Tracks not found. Run: make models && make track")
    return FileResponse(str(settings.tracks_path), media_type="application/json")


@app.get("/api/clip/info")
async def get_clip_info():
    clip = settings.clip_path
    frames_dir = settings.frames_dir
    return {
        "clip_exists": clip.exists(),
        "clip_size_mb": round(clip.stat().st_size / 1e6, 1) if clip.exists() else None,
        "frames_count": len(list(frames_dir.glob("frame_*.jpg"))) if frames_dir.exists() else 0,
        "clip_url": settings.clip_url,
        "clip_duration_secs": settings.clip_duration_secs,
    }


@app.post("/api/pipeline/start")
async def start_pipeline():
    if _pipeline_running:
        return {"status": "already_running"}
    if not _pipeline_ready():
        raise HTTPException(400, "Media not prepared. Run 'make fetch' first.")
    await _start_pipeline()
    return {"status": "started"}


_detected_events_path = settings.data_dir / "detected_events.json"
_detected_events_buf: list[dict] = []


def _persist_event(ev: dict) -> None:
    _detected_events_buf.append(ev)
    try:
        _detected_events_path.parent.mkdir(exist_ok=True)
        with open(_detected_events_path, "w") as f:
            json.dump(_detected_events_buf, f, indent=2, default=str)
    except Exception as exc:
        log.warning("failed to persist event: %s", exc)


@app.post("/api/pipeline/stop")
async def stop_pipeline():
    if not _pipeline_running:
        return {"status": "not_running"}
    await _stop_pipeline()
    return {"status": "stopped"}
