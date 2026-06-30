"""
Vision analyzer — reads video frames using Claude's vision capability.

For each sampled frame, asks Claude to:
  1. Read the scoreboard (home/away score, clock, quarter)
  2. Classify the on-court action (dunk, 3pt attempt, rebound, etc.)
  3. Identify which team and court region

Score changes anchor scoring events; action classification refines the event type.
Falls back to a deterministic mock when ANTHROPIC_API_KEY is absent.

Signal published to: signal.vision
"""
from __future__ import annotations
import asyncio
import base64
import json
import logging
import random
import re
import time
from pathlib import Path

from app.bus import bus, TOPIC_RAW_FRAMES, TOPIC_SIGNAL_VISION
from app.config import settings
from app.obs.metrics import metrics_registry
from app.schema import (
    EventType, RawFrame, Team, VisionScoreboard, VisionSignal,
)

log = logging.getLogger(__name__)

# Throttle concurrent Claude calls to avoid rate-limit bursts
_SEMAPHORE = asyncio.Semaphore(3)

_VISION_PROMPT = """\
You are analyzing a basketball broadcast frame. Extract exactly this JSON (no other text):

{
  "home_score": <integer or null>,
  "away_score": <integer or null>,
  "clock": "<MM:SS string or null>",
  "quarter": <integer 1-4 or null>,
  "action": "<one of: MADE_TWO, MADE_THREE, DUNK, FREE_THROW, TIMEOUT, TURNOVER, FOUL, OUT_OF_BOUNDS, REBOUND, STEAL, UNKNOWN>",
  "team": "<HOME, AWAY, or UNKNOWN>",
  "court_region": "<paint, mid-range, three-point-left, three-point-right, three-point-top, backcourt, null>",
  "confidence": <0.0-1.0 float>
}

Rules:
- Read the on-screen scoreboard CAREFULLY (digit by digit). If you cannot read it clearly, set scores/clock/quarter to null.
- Be CONSERVATIVE about scoring. Only use MADE_TWO / MADE_THREE / DUNK when the ball clearly goes THROUGH the hoop in this frame. A scoring play will be confirmed separately by a scoreboard change — do not guess a made basket from a shot attempt or a player near the rim.
- If a whistle/foul or contact is shown (referee signaling, free-throw setup), prefer FOUL or FREE_THROW over a made basket.
- Use OUT_OF_BOUNDS (ball leaving the court / sideline official call), REBOUND (a missed shot being grabbed), or STEAL (defender taking the ball) when they best describe the frame.
- Pick the single action that best describes what's happening RIGHT NOW. Use UNKNOWN when nothing notable is happening or you are unsure.
- confidence reflects how clearly you can see and interpret the frame.
"""


def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode()


def _parse_response(text: str) -> dict:
    # Extract JSON from response (Claude sometimes wraps in ```json blocks)
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"no JSON found in: {text[:200]}")
    return json.loads(match.group())


async def _call_claude_vision(frame_path: str) -> dict:
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    image_data = _encode_image(frame_path)
    async with _SEMAPHORE:
        response = await client.messages.create(
            model="claude-opus-4-8",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data}},
                    {"type": "text", "text": _VISION_PROMPT},
                ],
            }],
        )
    return _parse_response(response.content[0].text)


# --- Mock layer ---

_MOCK_EVENTS = [
    {"action": "MADE_THREE", "team": "HOME", "court_region": "three-point-right", "confidence": 0.88},
    {"action": "DUNK", "team": "AWAY", "court_region": "paint", "confidence": 0.92},
    {"action": "MADE_TWO", "team": "HOME", "court_region": "mid-range", "confidence": 0.76},
    {"action": "FREE_THROW", "team": "AWAY", "court_region": "paint", "confidence": 0.83},
    {"action": "REBOUND", "team": "HOME", "court_region": "paint", "confidence": 0.58},
    {"action": "TURNOVER", "team": "HOME", "court_region": "backcourt", "confidence": 0.61},
    {"action": "STEAL", "team": "AWAY", "court_region": "backcourt", "confidence": 0.64},
    {"action": "OUT_OF_BOUNDS", "team": "HOME", "court_region": None, "confidence": 0.52},
    {"action": "MADE_THREE", "team": "AWAY", "court_region": "three-point-left", "confidence": 0.90},
]

_mock_home = 0
_mock_away = 0
_mock_quarter = 1
_mock_clock = "12:00"


def _mock_vision(frame_index: int) -> dict:
    global _mock_home, _mock_away, _mock_quarter, _mock_clock
    ev = _MOCK_EVENTS[frame_index % len(_MOCK_EVENTS)]

    # Simulate score changes on scoring events
    if ev["action"] in ("MADE_THREE",) and ev["team"] == "HOME":
        _mock_home += 3
    elif ev["action"] in ("MADE_TWO", "DUNK") and ev["team"] == "HOME":
        _mock_home += 2
    elif ev["action"] in ("MADE_THREE",) and ev["team"] == "AWAY":
        _mock_away += 3
    elif ev["action"] in ("MADE_TWO", "DUNK") and ev["team"] == "AWAY":
        _mock_away += 2

    # Simulate clock ticking down
    minutes = 11 - (frame_index // 4)
    seconds = 59 - ((frame_index * 15) % 60)
    _mock_clock = f"{max(0,minutes):02d}:{max(0,seconds):02d}"
    if minutes < 0:
        _mock_quarter = min(4, _mock_quarter + 1)

    return {
        "home_score": _mock_home,
        "away_score": _mock_away,
        "clock": _mock_clock,
        "quarter": _mock_quarter,
        **ev,
    }


# Tracks last known scoreboard for score-delta detection
_last_home: int | None = None
_last_away: int | None = None


async def run_vision_analyzer(stop_event: asyncio.Event) -> None:
    global _last_home, _last_away
    q = bus.subscribe(TOPIC_RAW_FRAMES)
    use_mock = not settings.has_api_key

    if use_mock:
        log.warning("VISION: no API key found — running in mock mode (graceful degradation)")
    else:
        log.info("vision analyzer started with Claude API")

    while not stop_event.is_set():
        try:
            frame: RawFrame = await asyncio.wait_for(q.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        t_start = time.monotonic()
        data: dict = {}
        mock = use_mock

        try:
            if use_mock:
                data = _mock_vision(frame.frame_index)
                await asyncio.sleep(0.05)  # simulate small latency
            else:
                data = await _call_claude_vision(frame.frame_path)
        except Exception as exc:
            log.warning("vision error on frame %d: %s — falling back to mock", frame.frame_index, exc)
            data = _mock_vision(frame.frame_index)
            mock = True

        latency_ms = (time.monotonic() - t_start) * 1000

        home = data.get("home_score")
        away = data.get("away_score")
        score_changed = False
        score_delta = 0
        if home is not None and away is not None:
            if _last_home is not None and _last_away is not None:
                delta = (home + away) - (_last_home + _last_away)
                if delta > 0:
                    score_changed = True
                    score_delta = delta
            _last_home = home
            _last_away = away

        scoreboard = VisionScoreboard(
            home_score=home,
            away_score=away,
            clock=data.get("clock"),
            quarter=data.get("quarter"),
            score_changed=score_changed,
            score_delta=score_delta,
        )

        action_str = data.get("action", "UNKNOWN")
        try:
            action = EventType(action_str)
        except ValueError:
            action = EventType.UNKNOWN

        team_str = data.get("team", "UNKNOWN")
        try:
            team = Team(team_str)
        except ValueError:
            team = Team.UNKNOWN

        signal = VisionSignal(
            clip_ts=frame.clip_ts,
            frame_index=frame.frame_index,
            action=action,
            team=team,
            court_region=data.get("court_region"),
            scoreboard=scoreboard,
            confidence=float(data.get("confidence", 0.5)),
            mock=mock,
        )
        await bus.publish(TOPIC_SIGNAL_VISION, signal)
        metrics_registry.record_vision_signal(signal, latency_ms)

        log.debug(
            "vision frame %d (%.1fs): %s %s score=%s/%s conf=%.2f latency=%.0fms%s",
            frame.frame_index, frame.clip_ts, signal.action.value, signal.team.value,
            home, away, signal.confidence, latency_ms, " [mock]" if mock else "",
        )
        q.task_done()
