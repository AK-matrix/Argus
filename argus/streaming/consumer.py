"""Redis Streams consumer with consumer-group semantics.

Consumer groups give Kafka-like guarantees on Redis: multiple pipeline replicas
load-balance a stream, delivery is at-least-once, and unacknowledged entries stay
on the pending-entries list for recovery after a crash. Processing flow is
``XREADGROUP`` → handle → ``XACK``.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import msgpack
import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from argus.constants import DEFAULT_REDIS_URL
from argus.logging import get_logger

log = get_logger(__name__)


class RedisStreamConsumer:
    """Async consumer reading a stream through a named consumer group."""

    def __init__(
        self, redis_url: str = DEFAULT_REDIS_URL, client: aioredis.Redis | None = None
    ) -> None:
        # ``client`` injection keeps the round-trip testable against fakeredis.
        self._redis: aioredis.Redis = client if client is not None else aioredis.from_url(redis_url)

    async def ensure_group(self, stream: str, group: str) -> None:
        """Create the consumer group (and stream) if it does not yet exist."""
        try:
            await self._redis.xgroup_create(stream, group, id="0", mkstream=True)
            log.info("consumer_group_created", stream=stream, group=group)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise  # Any error other than "group already exists" is real.

    async def consume(
        self,
        stream: str,
        group: str,
        consumer_id: str,
        count: int = 100,
        block_ms: int = 1000,
    ) -> list[tuple[str, dict[str, object]]]:
        """Read up to ``count`` new messages; returns ``(id, payload)`` pairs.

        Blocks up to ``block_ms`` for new data. Callers must :meth:`ack` after
        successfully processing each returned id.
        """
        response: Any = await self._redis.xreadgroup(
            group, consumer_id, {stream: ">"}, count=count, block=block_ms
        )
        out: list[tuple[str, dict[str, object]]] = []
        for _stream_name, entries in response or []:
            for message_id, fields in entries:
                data = msgpack.unpackb(fields[b"d"], raw=False)
                out.append((message_id.decode(), data))
        return out

    async def ack(self, stream: str, group: str, *message_ids: str) -> None:
        """Acknowledge processed messages, removing them from the PEL."""
        if message_ids:
            await self._redis.xack(stream, group, *message_ids)

    async def close(self) -> None:
        await self._redis.aclose()

    async def __aenter__(self) -> RedisStreamConsumer:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
