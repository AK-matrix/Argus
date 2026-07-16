"""Integration test: TimescaleDB COPY bulk insert and the row-count gate.

Requires a reachable TimescaleDB (``TIMESCALE_URL``). Skipped when unavailable so
the unit suite stays hermetic; CI provides TimescaleDB as a service container.
"""

from __future__ import annotations

import os

import asyncpg
import pytest

from argus.constants import MSG_EXECUTE, MSG_NEW, SIDE_ASK, SIDE_BID
from argus.ingestion.models import OrderMessage
from argus.storage.timescale import TimescaleDBWriter

pytestmark = pytest.mark.integration

TIMESCALE_URL = os.environ.get("TIMESCALE_URL", "postgresql://argus:argus@localhost:5432/argus")


async def _db_available() -> bool:
    try:
        conn = await asyncpg.connect(TIMESCALE_URL, timeout=2)
    except Exception:  # noqa: BLE001
        return False
    await conn.close()
    return True


async def test_row_count_matches_message_count() -> None:
    if not await _db_available():
        pytest.skip("TimescaleDB not reachable")

    messages = [
        OrderMessage(i, MSG_NEW if i % 2 else MSG_EXECUTE, i, 100, 1_000_000 + i,
                     SIDE_BID if i % 2 else SIDE_ASK)
        for i in range(1, 5001)
    ]
    writer = TimescaleDBWriter(TIMESCALE_URL, batch_size=1000)
    await writer.connect()
    try:
        await writer.ensure_schema()
        async with writer._require_pool.acquire() as conn:  # noqa: SLF001
            await conn.execute("TRUNCATE lobster_messages")
        written = await writer.write_messages(messages)
        assert written == len(messages)
        # Phase 3 gate: stored row count equals the message count.
        assert await writer.count("lobster_messages") == len(messages)
    finally:
        await writer.close()
