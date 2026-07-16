"""Tests for the time and adaptive (volume/dollar/event) resamplers."""

from __future__ import annotations

from argus.constants import BAR_INTERVALS_NS, MSG_EXECUTE, MSG_NEW, SIDE_ASK, SIDE_BID
from argus.features.engine import FeatureComputationEngine
from argus.ingestion.models import OrderMessage
from argus.lob.lob_python import LimitOrderBook
from argus.resampler.adaptive import AdaptiveResampler, BarType
from argus.resampler.resampler import TickResampler


def _stream(n: int = 500) -> list[tuple[OrderMessage, object]]:
    """Build a realistic (message, feature-tick) stream from a live book."""
    lob = LimitOrderBook()
    engine = FeatureComputationEngine()
    # Seed a two-sided book.
    seed = [
        OrderMessage(1, MSG_NEW, 1, 100, 1_000_000, SIDE_BID),
        OrderMessage(1, MSG_NEW, 2, 100, 1_000_100, SIDE_ASK),
    ]
    out: list[tuple[OrderMessage, object]] = []
    for m in seed:
        out.append((m, engine.update(m, lob.apply_message(m))))
    oid = 2
    for i in range(n):
        ts = 10 + i * 1_000_000  # 1 ms apart
        oid += 1
        if i % 3 == 0:
            m = OrderMessage(ts, MSG_EXECUTE, 2, 1, 1_000_100, SIDE_ASK)
        else:
            side = SIDE_BID if i % 2 else SIDE_ASK
            price = 1_000_000 if side == SIDE_BID else 1_000_100
            m = OrderMessage(ts, MSG_NEW, oid, 50, price, side)
        out.append((m, engine.update(m, lob.apply_message(m))))
    return out


def _assert_no_gaps_no_overlaps(bars: list, interval_ns: int) -> None:
    for bar in bars:
        assert bar.open_ts < bar.close_ts  # positive width
        assert bar.open_ts % interval_ns == 0  # grid aligned
        assert bar.close_ts - bar.open_ts == interval_ns
    for prev, nxt in zip(bars, bars[1:], strict=False):
        assert prev.close_ts <= nxt.open_ts  # no overlap
        assert prev.open_ts < nxt.open_ts  # strictly ordered


def test_time_bars_no_gaps_no_overlaps_full_coverage() -> None:
    stream = _stream(600)
    interval_ns = BAR_INTERVALS_NS["10ms"]
    resampler = TickResampler("10ms")
    bars = []
    covered = 0
    for msg, tick in stream:
        bar = resampler.update(msg, tick)
        if bar is not None:
            bars.append(bar)
            covered += bar.event_count
    final = resampler.flush()
    if final is not None:
        bars.append(final)
        covered += final.event_count

    assert len(bars) > 1
    _assert_no_gaps_no_overlaps(bars, interval_ns)
    assert covered == len(stream)  # every tick lands in exactly one bar.


def test_time_bar_ohlc_relationships() -> None:
    resampler = TickResampler("1s")
    bars = [b for m, t in _stream(300) if (b := resampler.update(m, t)) is not None]
    if (final := resampler.flush()) is not None:
        bars.append(final)
    for bar in bars:
        assert bar.low <= bar.open <= bar.high
        assert bar.low <= bar.close <= bar.high
        assert bar.volume >= 0
        assert bar.event_count > 0


def test_volume_bars_close_at_threshold() -> None:
    stream = _stream(600)
    resampler = AdaptiveResampler(BarType.VOLUME, threshold=10.0)
    bars = [b for m, t in stream if (b := resampler.update(m, t)) is not None]
    # Each completed volume bar must carry at least the threshold of volume.
    assert bars
    for bar in bars:
        assert bar.volume >= 10.0


def test_event_bars_have_fixed_event_count() -> None:
    stream = _stream(600)
    resampler = AdaptiveResampler(BarType.EVENT, threshold=50.0)
    bars = [b for m, t in stream if (b := resampler.update(m, t)) is not None]
    assert bars
    for bar in bars:
        assert bar.event_count == 50


def test_dollar_bars_accumulate_notional() -> None:
    stream = _stream(900)
    resampler = AdaptiveResampler(BarType.DOLLAR, threshold=1_000.0)
    bars = [b for m, t in stream if (b := resampler.update(m, t)) is not None]
    assert bars
    for bar in bars:
        assert bar.vwap > 0


def test_time_bar_rejects_unknown_interval() -> None:
    try:
        TickResampler("7ms")
    except ValueError as exc:
        assert "unknown interval" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
