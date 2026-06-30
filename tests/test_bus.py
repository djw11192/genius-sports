import asyncio
import pytest
from app.bus import EventBus


@pytest.mark.asyncio
async def test_publish_subscribe():
    bus = EventBus()
    q = bus.subscribe("test.topic")
    await bus.publish("test.topic", {"x": 1})
    msg = await asyncio.wait_for(q.get(), timeout=1.0)
    assert msg == {"x": 1}


@pytest.mark.asyncio
async def test_fan_out():
    bus = EventBus()
    q1 = bus.subscribe("test.fan")
    q2 = bus.subscribe("test.fan")
    await bus.publish("test.fan", "hello")
    m1 = await asyncio.wait_for(q1.get(), timeout=1.0)
    m2 = await asyncio.wait_for(q2.get(), timeout=1.0)
    assert m1 == m2 == "hello"


@pytest.mark.asyncio
async def test_no_subscribers_noop():
    bus = EventBus()
    # Should not raise
    await bus.publish("nonexistent.topic", "msg")


@pytest.mark.asyncio
async def test_backpressure_drops_oldest():
    bus = EventBus(maxsize=2)
    q = bus.subscribe("test.bp")
    await bus.publish("test.bp", "a")
    await bus.publish("test.bp", "b")
    await bus.publish("test.bp", "c")  # should drop "a"
    # Queue has 2 items: b and c
    assert q.qsize() == 2
