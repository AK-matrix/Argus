"""Integration test: Redis Streams producer/consumer round trip.

Requires a reachable Redis (``REDIS_URL`` env var, default localhost:6379). The
test is skipped when no Redis is available so the unit suite stays hermetic; CI
provides Redis as a service container.
"""

from __future__ import annotations

import os
import uuid

import pytest
import redis.asyncio as aioredis

from argus.streaming.consumer import RedisStreamConsumer
from argus.streaming.producer import RedisStreamProducer

pytestmark = pytest.mark.integration

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")


async def _redis_available() -> bool:
    client = aioredis.from_url(REDIS_URL)
    try:
        await client.ping()
        return True
    except Exception:  # noqa: BLE001 — any connection failure means "unavailable".
        return False
    finally:
        await client.aclose()


async def test_producer_consumer_roundtrip() -> None:
    if not await _redis_available():
        pytest.skip("Redis not reachable")

    stream = f"argus:test:{uuid.uuid4().hex}"
    group = "pipeline"
    payload = {
        "symbol": "AAPL",
        "timestamp_ns": 34_200_000_000_000,
        "mid_price": 302.41,
        "ofi_10": -125.0,
        "lob_levels_10": [[302.40, 100.0, 302.45, 200.0]],
    }

    consumer = RedisStreamConsumer(REDIS_URL)
    producer = RedisStreamProducer(REDIS_URL)
    try:
        await consumer.ensure_group(stream, group)
        message_id = await producer.publish(stream, payload)

        received = await consumer.consume(stream, group, "consumer-1", count=10)
        assert len(received) == 1
        got_id, got_data = received[0]
        assert got_id == message_id
        # The consumer must read back byte-for-byte what the producer wrote.
        assert got_data == payload

        await consumer.ack(stream, group, got_id)
    finally:
        client = aioredis.from_url(REDIS_URL)
        await client.delete(stream)
        await client.aclose()
        await producer.close()
        await consumer.close()
