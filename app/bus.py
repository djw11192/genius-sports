"""
Async pub/sub event bus — models Kafka/Pulsar topic semantics without infrastructure.
Each topic is a named asyncio Queue. Consumers subscribe and receive messages in order.
This is the seam where a real broker (Kafka, Redpanda, Pulsar) would drop in:
swap publish()/subscribe() with producer.send() / consumer.poll() and the rest of the
pipeline is unchanged.
"""
from __future__ import annotations
import asyncio
import logging
from collections import defaultdict
from typing import Any, AsyncIterator

log = logging.getLogger(__name__)

# Topic names — mirrors Kafka topic naming convention
TOPIC_RAW_FRAMES = "raw.frames"
TOPIC_RAW_AUDIO = "raw.audio"
TOPIC_SIGNAL_AUDIO = "signal.audio"
TOPIC_SIGNAL_VISION = "signal.vision"
TOPIC_SIGNAL_COMMENTARY = "signal.commentary"
TOPIC_EVENTS_FUSED = "events.fused"
TOPIC_EVENTS_REVIEWED = "events.reviewed"
TOPIC_INSIGHTS = "insights"


class EventBus:
    def __init__(self, maxsize: int = 256):
        self._maxsize = maxsize
        # topic → list of subscriber queues (fan-out)
        self._subscribers: dict[str, list[asyncio.Queue]] = defaultdict(list)

    def subscribe(self, topic: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._maxsize)
        self._subscribers[topic].append(q)
        log.debug("subscribed to %s (total=%d)", topic, len(self._subscribers[topic]))
        return q

    async def publish(self, topic: str, message: Any) -> None:
        subs = self._subscribers.get(topic, [])
        if not subs:
            return
        for q in subs:
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                # Drop oldest message rather than blocking the publisher (backpressure via drop)
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                await q.put(message)

    async def consume(self, topic: str) -> AsyncIterator[Any]:
        q = self.subscribe(topic)
        while True:
            msg = await q.get()
            yield msg
            q.task_done()

    def topic_depths(self) -> dict[str, int]:
        return {t: sum(q.qsize() for q in qs) for t, qs in self._subscribers.items()}


# Module-level singleton shared across all pipeline components
bus = EventBus()
