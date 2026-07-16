"""Read-side backend shared by the gRPC and REST servers.

The pipeline process writes the latest book snapshot, feature vector, and
predictions into Redis; the API process reads them here. Keeping a single backend
means the two server front-ends never diverge in how they resolve a symbol's
state. Backtest results are read from the JSON the backtest runner emits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from argus.constants import DEFAULT_REDIS_URL, SNAPSHOT_LEVELS
from argus.features.models import FeatureTick
from argus.lob.models import COL_COUNT, COL_PRICE, COL_SIZE, LOBSnapshot
from argus.storage.redis_store import RedisFeatureStore


def snapshot_to_mapping(snapshot: LOBSnapshot, symbol: str) -> dict[str, Any]:
    """Serialise a snapshot's top levels to a transport-friendly mapping."""

    def side(arr: object) -> list[dict[str, float]]:
        import numpy as np

        rows = np.asarray(arr)
        return [
            {
                "price": float(rows[i, COL_PRICE]),
                "size": float(rows[i, COL_SIZE]),
                "order_count": float(rows[i, COL_COUNT]),
            }
            for i in range(rows.shape[0])
        ]

    return {
        "symbol": symbol,
        "timestamp_ns": snapshot.timestamp_ns,
        "bids": side(snapshot.bids),
        "asks": side(snapshot.asks),
    }


class ArgusBackend:
    """Resolves LOB / feature / prediction / backtest state for the API."""

    def __init__(
        self,
        redis_url: str = DEFAULT_REDIS_URL,
        store: RedisFeatureStore | None = None,
        backtest_results: str | Path = "backtest_results.json",
    ) -> None:
        self._store = store if store is not None else RedisFeatureStore(redis_url)
        self._backtest_path = Path(backtest_results)

    async def get_lob(self, symbol: str, levels: int = SNAPSHOT_LEVELS) -> dict[str, Any] | None:
        lob = await self._store.get_latest_lob(symbol)
        if lob is None:
            return None
        bids = lob.get("bids", [])
        asks = lob.get("asks", [])
        if isinstance(bids, list):
            lob["bids"] = bids[:levels]
        if isinstance(asks, list):
            lob["asks"] = asks[:levels]
        return lob

    async def get_features(self, symbol: str) -> dict[str, Any] | None:
        return await self._store.get_latest(symbol)

    async def get_prediction(self, symbol: str) -> dict[str, Any] | None:
        latest = await self._store.get_latest(symbol)
        if latest is None:
            return None
        return {
            "symbol": symbol,
            "timestamp_ns": latest.get("timestamp_ns", 0),
            "pred_up": latest.get("pred_up", 0.0),
            "pred_flat": latest.get("pred_flat", 0.0),
            "pred_down": latest.get("pred_down", 0.0),
        }

    def get_backtest(self, strategy: str | None = None) -> list[dict[str, Any]]:
        if not self._backtest_path.exists():
            return []
        results: list[dict[str, Any]] = json.loads(self._backtest_path.read_text(encoding="utf-8"))
        if strategy is not None:
            return [r for r in results if r.get("strategy") == strategy]
        return results

    async def publish_state(self, tick: FeatureTick, snapshot: LOBSnapshot) -> None:
        """Convenience for the pipeline: publish the latest tick and snapshot."""
        await self._store.set_latest(tick)
        await self._store.set_latest_lob(tick.symbol, snapshot_to_mapping(snapshot, tick.symbol))

    async def close(self) -> None:
        await self._store.close()
