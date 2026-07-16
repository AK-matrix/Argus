"""Redis hot feature store.

Keeps the latest feature vector per symbol in a Redis hash for O(1) API reads,
and appends the mid-price to a Redis TimeSeries (RedisTimeSeries, bundled in
redis-stack) for lightweight recent-history queries. TimeSeries writes degrade
to a no-op if the module is absent so the store also works on vanilla Redis.
"""

from __future__ import annotations

from typing import Any

import msgpack
import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from argus.constants import DEFAULT_REDIS_URL
from argus.features.models import FeatureTick
from argus.logging import get_logger

log = get_logger(__name__)


class RedisFeatureStore:
    """Latest-feature cache plus optional mid-price TimeSeries."""

    def __init__(
        self, redis_url: str = DEFAULT_REDIS_URL, client: aioredis.Redis | None = None
    ) -> None:
        self._redis: aioredis.Redis = client if client is not None else aioredis.from_url(redis_url)
        self._ts_checked = False
        self._ts_available = False

    async def set_latest(self, tick: FeatureTick) -> None:
        """Store the latest feature vector and append mid-price to its series."""
        key = f"argus:latest:{tick.symbol}"
        await self._redis.set(key, msgpack.packb(tick.to_mapping(), use_bin_type=True))
        await self._append_timeseries(tick)

    async def get_latest(self, symbol: str) -> dict[str, Any] | None:
        """Return the latest stored feature mapping, or ``None`` if absent."""
        raw = await self._redis.get(f"argus:latest:{symbol}")
        if raw is None:
            return None
        data: dict[str, Any] = msgpack.unpackb(raw, raw=False)
        return data

    async def set_latest_lob(self, symbol: str, snapshot: dict[str, object]) -> None:
        """Store the latest top-N book snapshot for the API's GetLOB endpoint."""
        key = f"argus:lob_latest:{symbol}"
        await self._redis.set(key, msgpack.packb(snapshot, use_bin_type=True))

    async def get_latest_lob(self, symbol: str) -> dict[str, Any] | None:
        raw = await self._redis.get(f"argus:lob_latest:{symbol}")
        if raw is None:
            return None
        data: dict[str, Any] = msgpack.unpackb(raw, raw=False)
        return data

    async def _append_timeseries(self, tick: FeatureTick) -> None:
        if not self._ts_checked:
            self._ts_available = await self._timeseries_supported()
            self._ts_checked = True
        if not self._ts_available:
            return
        try:
            await self._redis.execute_command(  # type: ignore[no-untyped-call]
                "TS.ADD", f"argus:mid:{tick.symbol}", tick.timestamp_ns // 1_000_000,
                tick.mid_price, "ON_DUPLICATE", "LAST",
            )
        except ResponseError as exc:
            log.warning("timeseries_add_failed", error=str(exc))

    async def _timeseries_supported(self) -> bool:
        try:
            modules = await self._redis.execute_command("MODULE", "LIST")  # type: ignore[no-untyped-call]
            return any(b"timeseries" in bytes(m).lower() for m in _flatten(modules))
        except ResponseError:
            return False

    async def close(self) -> None:
        await self._redis.aclose()


def _flatten(modules: object) -> list[bytes]:
    """Best-effort flatten of MODULE LIST output to a list of byte tokens."""
    out: list[bytes] = []
    if isinstance(modules, (list, tuple)):
        for item in modules:
            if isinstance(item, (bytes, bytearray)):
                out.append(bytes(item))
            elif isinstance(item, (list, tuple)):
                out.extend(_flatten(item))
    return out
