"""Hermetic Redis Streams round-trip using fakeredis.

Verifies the Phase 2 guarantee — the consumer reads back exactly what the
producer wrote — without needing a live Redis. The integration test in
``tests/integration`` exercises the same path against a real server in CI.
"""

from __future__ import annotations

import fakeredis.aioredis

from argus.streaming.consumer import RedisStreamConsumer
from argus.streaming.producer import RedisStreamProducer


async def test_roundtrip_preserves_payload() -> None:
    server = fakeredis.aioredis.FakeRedis()
    stream, group = "argus:features:AAPL", "pipeline"
    producer = RedisStreamProducer(client=server)
    consumer = RedisStreamConsumer(client=server)

    await consumer.ensure_group(stream, group)
    payloads = [
        {"timestamp_ns": 1, "mid_price": 302.41, "ofi_10": -12.0, "lob": [[1.0, 2.0]]},
        {"timestamp_ns": 2, "mid_price": 302.42, "ofi_10": 7.5, "lob": [[3.0, 4.0]]},
    ]
    ids = [await producer.publish(stream, p) for p in payloads]

    received = await consumer.consume(stream, group, "c1", count=10)
    assert [rid for rid, _ in received] == ids
    assert [data for _, data in received] == payloads
    await consumer.ack(stream, group, *ids)

    # After acking, nothing new remains for a fresh read.
    assert await consumer.consume(stream, group, "c1", count=10, block_ms=10) == []


async def test_ensure_group_is_idempotent() -> None:
    server = fakeredis.aioredis.FakeRedis()
    consumer = RedisStreamConsumer(client=server)
    await consumer.ensure_group("argus:lob:AAPL", "storage")
    await consumer.ensure_group("argus:lob:AAPL", "storage")  # must not raise.
