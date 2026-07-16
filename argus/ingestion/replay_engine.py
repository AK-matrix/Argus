"""Replay engine: turns the processed message CSV back into an ordered stream.

Modes mirror the PRD:

* ``INSTANT`` — no sleeping, as fast as the CPU allows (backtesting / training).
* ``REALTIME`` — sleep so inter-event gaps match the original nanosecond deltas.
* ``ACCELERATED`` — realtime compressed by a speed factor (e.g. 100x for demos).

Multiple files (multi-day, multi-symbol) are merged into a single globally
timestamp-ordered stream with :func:`heapq.merge`, which is a lazy k-way merge
over the already-sorted per-file iterators — O(1) memory beyond the file
buffers.
"""

from __future__ import annotations

import asyncio
import heapq
import time
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from argus.constants import NS_PER_SECOND, TARGET_SYMBOL
from argus.ingestion.models import OrderMessage
from argus.logging import get_logger

log = get_logger(__name__)


class ReplayMode(Enum):
    INSTANT = "INSTANT"
    REALTIME = "REALTIME"
    ACCELERATED = "ACCELERATED"


@dataclass(slots=True)
class ReplaySpec:
    """One message file to replay, tagged with its symbol."""

    path: str | Path
    symbol: str = TARGET_SYMBOL


def read_messages_csv(path: str | Path, symbol: str = TARGET_SYMBOL) -> Iterator[OrderMessage]:
    """Stream :class:`OrderMessage` rows from a processed message CSV.

    O(1) memory: the file is read line by line, never loaded whole.
    """
    with Path(path).open("r", encoding="ascii") as handle:
        header = handle.readline()  # discard the column header.
        if not header:
            return
        for line in handle:
            ts, mtype, ref, shares, price, side = line.split(",")
            yield OrderMessage(
                timestamp_ns=int(ts),
                msg_type=int(mtype),
                order_ref=int(ref),
                shares=int(shares),
                price=int(price),
                side=int(side),
                symbol=symbol,
            )


class ReplayEngine:
    """Replays one or more message files as a timestamp-ordered event stream."""

    def __init__(self, mode: ReplayMode = ReplayMode.INSTANT, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self._mode = mode
        self._speed = speed

    def stream(self, specs: Iterable[ReplaySpec]) -> Iterator[OrderMessage]:
        """Synchronous, INSTANT-only merged stream (used by replay/training)."""
        iterators = [read_messages_csv(s.path, s.symbol) for s in specs]
        yield from heapq.merge(*iterators, key=lambda m: m.timestamp_ns)

    async def replay(self, specs: Iterable[ReplaySpec]) -> AsyncIterator[OrderMessage]:
        """Async merged stream honouring the configured replay mode."""
        merged = self.stream(specs)
        if self._mode is ReplayMode.INSTANT:
            for msg in merged:
                yield msg
            return

        # Time-faithful replay: anchor the first event to the wall clock and pace
        # subsequent events by their original deltas (scaled by ``speed``).
        scale = 1.0 if self._mode is ReplayMode.REALTIME else 1.0 / self._speed
        anchor_event_ns: int | None = None
        anchor_wall = time.perf_counter()
        for msg in merged:
            if anchor_event_ns is None:
                anchor_event_ns = msg.timestamp_ns
            target_elapsed = (msg.timestamp_ns - anchor_event_ns) / NS_PER_SECOND * scale
            drift = target_elapsed - (time.perf_counter() - anchor_wall)
            if drift > 0:
                await asyncio.sleep(drift)
            yield msg
