"""
Human-in-the-loop review queue.

Events with confidence below CONF_THRESHOLD_AUTO but above CONF_THRESHOLD_REVIEW
are placed here for human confirmation/rejection. Confirmed events are re-published
to events.reviewed; rejected events are counted as rejections.

This mirrors the JD requirement: "identifying and handling uncertainty in model outputs,
such as confidence scoring, validation checks, and human-in-the-loop workflows."
"""
from __future__ import annotations
import asyncio
import logging
import time
from typing import Optional

from app.bus import bus, TOPIC_EVENTS_FUSED, TOPIC_EVENTS_REVIEWED
from app.config import settings
from app.obs.metrics import metrics_registry
from app.schema import FusedEvent, ReviewDecision, ReviewItem

log = logging.getLogger(__name__)


class ReviewQueue:
    def __init__(self):
        self._items: dict[str, ReviewItem] = {}
        self._lock = asyncio.Lock()

    async def enqueue(self, event: FusedEvent) -> ReviewItem:
        item = ReviewItem(event=event)
        async with self._lock:
            self._items[event.event_id] = item
        log.info("REVIEW QUEUE: event %s (conf=%.2f) awaiting human decision", event.event_id, event.confidence)
        return item

    async def decide(self, event_id: str, decision: ReviewDecision) -> Optional[ReviewItem]:
        async with self._lock:
            item = self._items.get(event_id)
            if not item:
                return None
            item.decision = decision
            item.decided_at = time.time()
            del self._items[event_id]

        if decision == ReviewDecision.CONFIRMED:
            confirmed_event = item.event.model_copy(update={"auto_accepted": True, "needs_review": False})
            await bus.publish(TOPIC_EVENTS_REVIEWED, confirmed_event)
            log.info("HITL CONFIRMED: %s", event_id)
        else:
            metrics_registry.record_rejection()
            log.info("HITL REJECTED: %s", event_id)

        return item

    async def pending_items(self) -> list[ReviewItem]:
        async with self._lock:
            return list(self._items.values())

    async def auto_expire(self, max_age_secs: float = 60.0) -> None:
        """Auto-expire stale review items (no human available)."""
        now = time.time()
        async with self._lock:
            stale = [eid for eid, item in self._items.items() if now - item.queued_at > max_age_secs]
            for eid in stale:
                del self._items[eid]
                log.debug("auto-expired review item %s", eid)


review_queue = ReviewQueue()


async def run_review_router(stop_event: asyncio.Event) -> None:
    """Route low-confidence events from events.fused into the review queue."""
    q = bus.subscribe(TOPIC_EVENTS_FUSED)
    log.info("review router started")

    while not stop_event.is_set():
        try:
            event: FusedEvent = await asyncio.wait_for(q.get(), timeout=1.0)
        except asyncio.TimeoutError:
            await review_queue.auto_expire()
            continue

        if event.needs_review:
            await review_queue.enqueue(event)

        q.task_done()
