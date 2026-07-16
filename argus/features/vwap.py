"""Streaming VWAP over rolling time windows.

Volume-weighted average price is maintained over 1s/10s/60s trailing windows.
Each window keeps a deque of ``(timestamp, notional, volume)`` for executions and
running sums of notional and volume, so eviction of expired trades and the VWAP
read are both O(1) amortized. When a window holds no trades the VWAP falls back
to the most recent mid so the feature is always finite.
"""

from __future__ import annotations

from collections import deque

from argus.constants import VWAP_WINDOWS_NS


class _RollingVWAP:
    """VWAP over a single trailing window of ``window_ns`` nanoseconds."""

    __slots__ = ("_window_ns", "_events", "_notional", "_volume")

    def __init__(self, window_ns: int) -> None:
        self._window_ns = window_ns
        self._events: deque[tuple[int, float, float]] = deque()
        self._notional = 0.0
        self._volume = 0.0

    def add_trade(self, timestamp_ns: int, price: float, volume: float) -> None:
        notional = price * volume
        self._events.append((timestamp_ns, notional, volume))
        self._notional += notional
        self._volume += volume
        self._evict(timestamp_ns)

    def _evict(self, now_ns: int) -> None:
        cutoff = now_ns - self._window_ns
        events = self._events
        while events and events[0][0] < cutoff:
            _, notional, volume = events.popleft()
            self._notional -= notional
            self._volume -= volume

    def value(self, now_ns: int, fallback: float) -> float:
        self._evict(now_ns)
        if self._volume > 0:
            return self._notional / self._volume
        return fallback


class StreamingVWAP:
    """Rolling VWAP across all configured windows (1s/10s/60s)."""

    __slots__ = ("_windows",)

    def __init__(self) -> None:
        self._windows = [_RollingVWAP(w) for w in VWAP_WINDOWS_NS]

    def add_trade(self, timestamp_ns: int, price: float, volume: float) -> None:
        for window in self._windows:
            window.add_trade(timestamp_ns, price, volume)

    def values(self, now_ns: int, fallback: float) -> tuple[float, ...]:
        """VWAP per window, evaluated at ``now_ns`` with a ``fallback`` mid."""
        return tuple(window.value(now_ns, fallback) for window in self._windows)
