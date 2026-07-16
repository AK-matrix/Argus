"""Adaptive resampler: information-driven bars (volume / dollar / event).

Time bars oversample quiet periods and undersample bursts. Information-driven
bars (Lopez de Prado 2018) close after a fixed quantity of *activity* instead of
a fixed duration, producing more statistically homogeneous (less
heteroskedastic) series for model training:

* ``VOLUME`` — close after N shares trade.
* ``DOLLAR`` — close after $N of notional trades (the volume clock, Easley 2012).
* ``EVENT``  — close after N order-book events.

Each closed bar's ``[open_ts, close_ts)`` is contiguous with the next, so bars
never overlap and cover every event exactly once.
"""

from __future__ import annotations

from enum import Enum

from argus.constants import ITCH_PRICE_SCALE, MSG_EXECUTE
from argus.features.models import FeatureTick
from argus.ingestion.models import OrderMessage
from argus.resampler.models import FeatureBar
from argus.resampler.resampler import _BarBuilder


class BarType(Enum):
    TIME = "time"
    VOLUME = "volume"
    DOLLAR = "dollar"
    EVENT = "event"


class AdaptiveResampler:
    """Emits information-driven bars once an accumulator crosses ``threshold``."""

    def __init__(self, bar_type: BarType, threshold: float, symbol: str = "AAPL") -> None:
        if bar_type is BarType.TIME:
            raise ValueError("use TickResampler for time bars")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._bar_type = bar_type
        self._threshold = threshold
        self._symbol = symbol
        self._builder: _BarBuilder | None = None
        self._accumulator = 0.0

    def update(self, msg: OrderMessage, tick: FeatureTick) -> FeatureBar | None:
        """Feed one tick; return a bar when the activity threshold is reached."""
        if self._builder is None:
            self._builder = _BarBuilder(
                self._symbol, self._bar_type.value, self._bar_type.value, msg.timestamp_ns
            )
        self._builder.add(msg, tick)
        self._accumulator += self._increment(msg)

        if self._accumulator >= self._threshold:
            bar = self._builder.build(msg.timestamp_ns)
            self._builder = None
            self._accumulator = 0.0
            return bar
        return None

    def flush(self) -> FeatureBar | None:
        if self._builder is not None and self._builder.event_count > 0:
            bar = self._builder.build(self._builder.close_ts)
            self._builder = None
            self._accumulator = 0.0
            return bar
        return None

    def _increment(self, msg: OrderMessage) -> float:
        if self._bar_type is BarType.EVENT:
            return 1.0
        if msg.msg_type != MSG_EXECUTE:
            return 0.0
        if self._bar_type is BarType.VOLUME:
            return float(msg.shares)
        # DOLLAR: notional traded.
        return float(msg.shares) * (msg.price / ITCH_PRICE_SCALE)
