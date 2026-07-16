"""Bar model produced by the resampler."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class FeatureBar:
    """An OHLCV + microstructure bar over a resampling window.

    ``open_ts``/``close_ts`` delimit the half-open interval ``[open_ts,
    close_ts)`` the bar covers. OHLC is taken from the mid-price; ``volume`` and
    the VWAP are accumulated from executions within the window.
    """

    symbol: str
    bar_type: str
    interval: str
    open_ts: int
    close_ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float
    trade_count: int
    event_count: int
    ofi_sum: float

    def to_mapping(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "bar_type": self.bar_type,
            "interval": self.interval,
            "open_ts": self.open_ts,
            "close_ts": self.close_ts,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "vwap": self.vwap,
            "trade_count": self.trade_count,
            "event_count": self.event_count,
            "ofi_sum": self.ofi_sum,
        }
