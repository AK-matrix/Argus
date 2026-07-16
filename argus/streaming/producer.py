"""Redis Streams producer.

Messages are msgpack-serialized under a single ``d`` field — msgpack is faster
and more compact than JSON for the numeric-heavy feature payloads while staying
schema-flexible. Streams are capped with an approximate ``MAXLEN`` so memory
stays bounded during a long replay without paying for exact trimming.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any, cast

import msgpack
import redis.asyncio as aioredis

from argus.constants import DEFAULT_REDIS_URL, STREAM_MAXLEN
from argus.logging import get_logger

log = get_logger(__name__)


class RedisStreamProducer:
    """Async publisher over Redis Streams (``XADD``)."""

    def __init__(
        self,
        redis_url: str = DEFAULT_REDIS_URL,
        maxlen: int = STREAM_MAXLEN,
        client: aioredis.Redis | None = None,
    ) -> None:
        # ``client`` injection keeps the round-trip testable against fakeredis.
        self._redis: aioredis.Redis = client if client is not None else aioredis.from_url(redis_url)
        self._maxlen = maxlen

    async def publish(self, stream: str, data: dict[str, object]) -> str:
        """Publish ``data`` to ``stream``; returns the Redis-assigned message id."""
        # redis-py types XADD's field mapping invariantly; cast past the noise.
        payload = cast(Any, {"d": msgpack.packb(data, use_bin_type=True)})
        message_id = await self._redis.xadd(
            stream, payload, maxlen=self._maxlen, approximate=True
        )
        if isinstance(message_id, (bytes, bytearray)):
            return message_id.decode()
        return str(message_id)

    async def close(self) -> None:
        await self._redis.aclose()

    async def __aenter__(self) -> RedisStreamProducer:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
