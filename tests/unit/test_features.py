"""Unit tests for the feature computation engine and its components."""

from __future__ import annotations

import math

import numpy as np

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_ASK,
    SIDE_BID,
)
from argus.features.engine import FeatureComputationEngine
from argus.features.microprice import MicropriceComputer, spread_bps
from argus.features.ofi import DecomposedOFIComputer, OFIComputer
from argus.features.volatility import RealizedVolatilityEstimator
from argus.features.vwap import StreamingVWAP
from argus.ingestion.models import OrderMessage
from argus.lob.lob_python import LimitOrderBook


def _seed_book(lob: LimitOrderBook, ts: int = 1) -> None:
    """A small two-sided book: bids at 100.00/99.99, asks at 100.01/100.02."""
    lob.apply(OrderMessage(ts, MSG_NEW, 1, 100, 1_000_000, SIDE_BID))
    lob.apply(OrderMessage(ts, MSG_NEW, 2, 200, 999_900, SIDE_BID))
    lob.apply(OrderMessage(ts, MSG_NEW, 3, 150, 1_000_100, SIDE_ASK))
    lob.apply(OrderMessage(ts, MSG_NEW, 4, 250, 1_000_200, SIDE_ASK))


def test_decomposed_ofi_sums_to_total() -> None:
    """ofi_new + ofi_cancel + ofi_exec must equal the top-10 OFI increment."""
    ofi = OFIComputer()
    lob = LimitOrderBook()
    lob.apply(OrderMessage(1, MSG_NEW, 1, 100, 1_000_000, SIDE_BID))
    ofi.update(lob.get_top_n(20))  # establish baseline.

    lob.apply(OrderMessage(2, MSG_NEW, 2, 300, 1_000_000, SIDE_BID))
    depths = ofi.update(lob.get_top_n(20))
    parts = DecomposedOFIComputer.decompose(depths[10], MSG_NEW)
    assert sum(parts) == depths[10]
    assert parts[0] == depths[10]  # routed entirely to the "new" bucket.
    assert parts[1] == 0.0 and parts[2] == 0.0


def test_microprice_between_bid_and_ask() -> None:
    lob = LimitOrderBook()
    _seed_book(lob)
    snap = lob.get_top_n(20)
    micro = MicropriceComputer().update(snap)
    assert snap.best_bid <= micro <= snap.best_ask


def test_spread_bps_positive_and_finite() -> None:
    lob = LimitOrderBook()
    _seed_book(lob)
    snap = lob.get_top_n(20)
    val = spread_bps(snap)
    assert val > 0
    assert math.isfinite(val)


def test_spread_bps_one_sided_book_is_zero() -> None:
    lob = LimitOrderBook()
    lob.apply(OrderMessage(1, MSG_NEW, 1, 100, 1_000_000, SIDE_BID))
    assert spread_bps(lob.get_top_n(20)) == 0.0


def test_realized_vol_non_negative() -> None:
    rv = RealizedVolatilityEstimator()
    outs = [rv.update(m) for m in (100.0, 100.5, 99.8, 101.2, 100.1)]
    for triple in outs:
        assert all(v >= 0 and math.isfinite(v) for v in triple)


def test_vwap_tracks_trades_and_falls_back() -> None:
    vwap = StreamingVWAP()
    # No trades yet: falls back to the provided mid.
    assert vwap.values(0, fallback=100.0) == (100.0, 100.0, 100.0)
    vwap.add_trade(1_000_000_000, price=101.0, volume=100.0)
    vwap.add_trade(1_000_000_000, price=103.0, volume=100.0)
    v1s, _v10s, _v60s = vwap.values(1_000_000_000, fallback=0.0)
    assert v1s == 102.0  # size-weighted average of 101 and 103.


def test_queue_imbalance_sign() -> None:
    """More bid-side orders than ask-side => positive queue imbalance."""
    lob = LimitOrderBook()
    lob.apply(OrderMessage(1, MSG_NEW, 1, 100, 1_000_000, SIDE_BID))
    lob.apply(OrderMessage(1, MSG_NEW, 2, 100, 1_000_000, SIDE_BID))
    lob.apply(OrderMessage(1, MSG_NEW, 3, 100, 1_000_100, SIDE_ASK))
    engine = FeatureComputationEngine()
    tick = engine.update(OrderMessage(1, MSG_NEW, 3, 100, 1_000_100, SIDE_ASK), lob.get_top_n(20))
    assert tick.queue_imb_1 > 0  # 2 bid orders vs 1 ask order at level 1.


def test_engine_emits_finite_features() -> None:
    """Every FeatureTick field must be finite over a mixed message sequence."""
    lob = LimitOrderBook()
    engine = FeatureComputationEngine()
    stream = [
        OrderMessage(1, MSG_NEW, 1, 100, 1_000_000, SIDE_BID),
        OrderMessage(2, MSG_NEW, 2, 200, 999_900, SIDE_BID),
        OrderMessage(3, MSG_NEW, 3, 150, 1_000_100, SIDE_ASK),
        OrderMessage(4, MSG_NEW, 4, 250, 1_000_200, SIDE_ASK),
        OrderMessage(5, MSG_EXECUTE, 3, 50, 1_000_100, SIDE_ASK),
        OrderMessage(6, MSG_CANCEL_FULL, 2, 0, 999_900, SIDE_BID),
        OrderMessage(7, MSG_NEW, 5, 300, 1_000_000, SIDE_BID),
    ]
    for msg in stream:
        snap = lob.apply_message(msg)
        tick = engine.update(msg, snap)
        mapping = tick.to_mapping()
        for key, value in mapping.items():
            if isinstance(value, float):
                assert math.isfinite(value), f"{key} is not finite: {value}"
        assert np.isfinite(tick.lob_levels_10).all()
