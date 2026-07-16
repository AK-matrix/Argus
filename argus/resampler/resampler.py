"""Time-bar resampler: irregular event stream -> fixed-interval OHLCV bars.

Bars are aligned to a fixed grid: a tick at time ``t`` belongs to bucket
``t // interval_ns``, and the emitted bar spans ``[bucket·interval, (bucket+1)·
interval)``. Bars are therefore aligned, non-overlapping, and cover every input
tick exactly once (no gaps, no overlaps). Empty buckets produce no bar — the
stream is sparse — which the ``no-gaps`` guarantee interprets as "every event is
covered by exactly one bar" rather than materialising millions of empty 1 ms
windows across idle pre-market stretches.
"""

from __future__ import annotations

from argus.constants import BAR_INTERVALS_NS, ITCH_PRICE_SCALE, MSG_EXECUTE
from argus.features.models import FeatureTick
from argus.ingestion.models import OrderMessage
from argus.resampler.models import FeatureBar


class _BarBuilder:
    """Accumulates OHLCV + microstructure state for one in-progress bar."""

    __slots__ = (
        "symbol",
        "bar_type",
        "interval",
        "open_ts",
        "close_ts",
        "_open",
        "_high",
        "_low",
        "_close",
        "volume",
        "_notional",
        "trade_count",
        "event_count",
        "ofi_sum",
    )

    def __init__(self, symbol: str, bar_type: str, interval: str, open_ts: int) -> None:
        self.symbol = symbol
        self.bar_type = bar_type
        self.interval = interval
        self.open_ts = open_ts
        self.close_ts = open_ts
        self._open = 0.0
        self._high = float("-inf")
        self._low = float("inf")
        self._close = 0.0
        self.volume = 0.0
        self._notional = 0.0
        self.trade_count = 0
        self.event_count = 0
        self.ofi_sum = 0.0

    def add(self, msg: OrderMessage, tick: FeatureTick) -> None:
        mid = tick.mid_price
        if self.event_count == 0:
            self._open = mid
        self._high = max(self._high, mid)
        self._low = min(self._low, mid)
        self._close = mid
        self.close_ts = msg.timestamp_ns
        self.event_count += 1
        self.ofi_sum += tick.ofi_10
        if msg.msg_type == MSG_EXECUTE:
            shares = float(msg.shares)
            price = msg.price / ITCH_PRICE_SCALE
            self.volume += shares
            self._notional += shares * price
            self.trade_count += 1

    def build(self, close_ts: int) -> FeatureBar:
        vwap = self._notional / self.volume if self.volume > 0 else self._close
        return FeatureBar(
            symbol=self.symbol,
            bar_type=self.bar_type,
            interval=self.interval,
            open_ts=self.open_ts,
            close_ts=close_ts,
            open=self._open,
            high=self._high if self._high != float("-inf") else self._open,
            low=self._low if self._low != float("inf") else self._open,
            close=self._close,
            volume=self.volume,
            vwap=vwap,
            trade_count=self.trade_count,
            event_count=self.event_count,
            ofi_sum=self.ofi_sum,
        )


class TickResampler:
    """Resamples a tick stream into fixed-interval time bars."""

    def __init__(self, interval: str, symbol: str = "AAPL") -> None:
        if interval not in BAR_INTERVALS_NS:
            raise ValueError(f"unknown interval {interval!r}; choose from {list(BAR_INTERVALS_NS)}")
        self._interval = interval
        self._interval_ns = BAR_INTERVALS_NS[interval]
        self._symbol = symbol
        self._bucket: int | None = None
        self._builder: _BarBuilder | None = None

    def update(self, msg: OrderMessage, tick: FeatureTick) -> FeatureBar | None:
        """Feed one tick; return a completed bar when the bucket rolls over."""
        bucket = msg.timestamp_ns // self._interval_ns
        emitted: FeatureBar | None = None
        if self._bucket is None:
            self._start(bucket)
        elif bucket != self._bucket:
            emitted = self._close_current()
            self._start(bucket)
        assert self._builder is not None
        self._builder.add(msg, tick)
        return emitted

    def flush(self) -> FeatureBar | None:
        """Emit the final in-progress bar, if any."""
        if self._builder is not None and self._builder.event_count > 0:
            bar = self._close_current()
            self._bucket = None
            self._builder = None
            return bar
        return None

    def _start(self, bucket: int) -> None:
        self._bucket = bucket
        self._builder = _BarBuilder(
            self._symbol, "time", self._interval, bucket * self._interval_ns
        )

    def _close_current(self) -> FeatureBar:
        assert self._bucket is not None and self._builder is not None
        return self._builder.build((self._bucket + 1) * self._interval_ns)
