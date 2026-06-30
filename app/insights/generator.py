"""
Insight generator — produces natural-language play-by-play and higher-order insights.

For each fused event, calls Claude text to generate a broadcast-quality one-liner
and, after accumulating several events, generates a higher-order insight
(e.g. "the home team has hit 4 three-pointers in the last 3 minutes").

Falls back to templated mock insights when no API key is present.

Publishes to: insights
"""
from __future__ import annotations
import asyncio
import logging
import time
from collections import deque

from app.bus import bus, TOPIC_EVENTS_FUSED, TOPIC_INSIGHTS
from app.config import settings
from app.obs.metrics import metrics_registry
from app.schema import FusedEvent, Insight

log = logging.getLogger(__name__)

_SEMAPHORE = asyncio.Semaphore(2)

_TEMPLATES: dict[str, list[str]] = {
    "MADE_THREE": [
        "{team} connects from downtown for three! Score: {score}",
        "Deep three by {team}! That's {score} on the board.",
        "{team} drains the three-pointer. {score} now.",
    ],
    "DUNK": [
        "{team} throws it DOWN! Crowd goes wild! {score}",
        "Massive dunk by {team}. {score}",
        "{team} flushes it! That's two the hard way. {score}",
    ],
    "MADE_TWO": [
        "{team} scores two. {score}",
        "{team} gets the mid-range jumper to fall. {score}",
        "Two for {team}. {score}",
    ],
    "FREE_THROW": [
        "{team} splits the free throws. {score}",
        "Free throw good for {team}. {score}",
    ],
    "TURNOVER": [
        "Turnover by {team}. Change of possession.",
        "{team} gives it away.",
    ],
    "FOUL": [
        "Foul called on {team}.",
        "{team} picks up the foul.",
    ],
    "OUT_OF_BOUNDS": [
        "Ball out of bounds off {team}. Possession changes.",
        "{team} knocks it out of bounds.",
    ],
    "REBOUND": [
        "{team} hauls in the rebound.",
        "Board grabbed by {team}.",
    ],
    "STEAL": [
        "{team} with the steal! Fast break coming.",
        "Picked off by {team}!",
    ],
    "TIMEOUT": [
        "Timeout called. Teams regroup.",
    ],
    "UNKNOWN": [
        "Action on the court.",
    ],
}

_template_idx: dict[str, int] = {}


def _mock_insight(event: FusedEvent) -> str:
    key = event.event_type.value
    templates = _TEMPLATES.get(key, _TEMPLATES["UNKNOWN"])
    idx = _template_idx.get(key, 0)
    _template_idx[key] = (idx + 1) % len(templates)
    tmpl = templates[idx]

    team = event.team.value.title() if event.team.value != "UNKNOWN" else "Home team"
    sb = event.scoreboard
    if sb and sb.home_score is not None:
        score = f"Home {sb.home_score}–{sb.away_score} Away"
    else:
        score = ""
    return tmpl.format(team=team, score=score).strip()


_INSIGHT_PROMPT_TMPL = """\
You are a sports broadcaster generating a single, concise play-by-play line for a basketball event.

Event details:
- Type: {event_type}
- Team: {team}
- Scoreboard: {score}
- Clock: {clock}, Q{quarter}
- Court region: {region}
- Confidence: {conf:.0%}

Write exactly ONE sentence (max 15 words) as if announcing it live. Be energetic but precise.
"""

_recent_for_meta: deque[FusedEvent] = deque(maxlen=10)


async def _call_claude_insight(event: FusedEvent) -> str:
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    sb = event.scoreboard
    score = f"Home {sb.home_score}–{sb.away_score} Away" if sb and sb.home_score is not None else "unknown"
    clock = sb.clock if sb else "?"
    quarter = sb.quarter if sb else "?"
    region = event.vision_evidence.court_region if event.vision_evidence else "unknown"

    prompt = _INSIGHT_PROMPT_TMPL.format(
        event_type=event.event_type.value,
        team=event.team.value,
        score=score,
        clock=clock,
        quarter=quarter,
        region=region or "unknown",
        conf=event.confidence,
    )
    async with _SEMAPHORE:
        response = await client.messages.create(
            model="claude-haiku-4-5-20251001",  # fast + cheap for real-time insight generation
            max_tokens=80,
            messages=[{"role": "user", "content": prompt}],
        )
    return response.content[0].text.strip().strip('"')


async def run_insight_generator(stop_event: asyncio.Event) -> None:
    q = bus.subscribe(TOPIC_EVENTS_FUSED)
    use_mock = not settings.has_api_key

    if use_mock:
        log.warning("INSIGHTS: no API key — using templated mock insights")
    else:
        log.info("insight generator started with Claude API")

    while not stop_event.is_set():
        try:
            event: FusedEvent = await asyncio.wait_for(q.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        mock = use_mock
        text = ""
        try:
            if use_mock:
                text = _mock_insight(event)
            else:
                text = await _call_claude_insight(event)
        except Exception as exc:
            log.warning("insight generation failed: %s — using mock", exc)
            text = _mock_insight(event)
            mock = True

        _recent_for_meta.append(event)

        insight = Insight(event_id=event.event_id, text=text, mock=mock)
        await bus.publish(TOPIC_INSIGHTS, insight)
        metrics_registry.record_insight()
        log.info("INSIGHT [%s]: %s", event.event_id, text)

        q.task_done()
