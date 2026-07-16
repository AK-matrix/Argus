"""Property-based and unit tests for the price-time priority order book.

The Hypothesis test replays arbitrary sequences of valid, non-crossing messages
and asserts all seven invariants after every message. Bids and asks are drawn
from disjoint price bands so the generated stream can never cross the book — the
same guarantee real ITCH provides (it only reports orders that already rest after
matching), which a pure reconstruction engine relies on.
"""

from __future__ import annotations

import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_ASK,
    SIDE_BID,
)
from argus.ingestion.models import OrderMessage
from argus.lob.lob_python import LimitOrderBook
from argus.lob.validator import validate_full

# Disjoint price bands (wire integers) keep bids strictly below asks.
BID_PRICES = st.integers(min_value=9900, max_value=9999).map(lambda x: x * 100)
ASK_PRICES = st.integers(min_value=10001, max_value=10100).map(lambda x: x * 100)

_op = st.fixed_dictionaries(
    {
        "kind": st.sampled_from(["new_bid", "new_ask", "remove"]),
        "bid_price": BID_PRICES,
        "ask_price": ASK_PRICES,
        "size": st.integers(min_value=1, max_value=1000),
        "reduce": st.integers(min_value=1, max_value=1000),
        "remove_type": st.sampled_from([MSG_CANCEL_FULL, MSG_CANCEL_PARTIAL, MSG_EXECUTE]),
        "pick": st.integers(min_value=0, max_value=1_000_000),
    }
)


def make_order(order_id: int, price: int, size: int, side: int, ts: int = 1) -> OrderMessage:
    return OrderMessage(ts, MSG_NEW, order_id, size, price, side)


@settings(max_examples=250, deadline=None)
@given(st.lists(_op, min_size=1, max_size=400))
def test_lob_invariants_after_arbitrary_messages(ops: list[dict[str, object]]) -> None:
    """All 7 invariants hold after any valid non-crossing message sequence."""
    lob = LimitOrderBook(strict=True)
    ids = itertools.count(1)
    clock = itertools.count(1)
    # order_id -> (side, current_size)
    active: dict[int, tuple[int, int]] = {}
    prev_ts = 0

    for op in ops:
        kind = op["kind"]
        ts = next(clock)
        if kind in ("new_bid", "new_ask"):
            oid = next(ids)
            side = SIDE_BID if kind == "new_bid" else SIDE_ASK
            price = op["bid_price"] if side == SIDE_BID else op["ask_price"]  # type: ignore[assignment]
            size = int(op["size"])  # type: ignore[arg-type]
            lob.apply(make_order(oid, int(price), size, side, ts))  # type: ignore[arg-type]
            active[oid] = (side, size)
        elif active:
            oid = sorted(active)[int(op["pick"]) % len(active)]  # type: ignore[arg-type]
            side, size = active[oid]
            rtype = int(op["remove_type"])  # type: ignore[arg-type]
            if rtype == MSG_CANCEL_PARTIAL:
                shares = min(int(op["reduce"]), size)  # type: ignore[arg-type]
                lob.apply(OrderMessage(ts, MSG_CANCEL_PARTIAL, oid, shares, 0, side))
                if shares >= size:
                    del active[oid]
                else:
                    active[oid] = (side, size - shares)
            else:
                lob.apply(OrderMessage(ts, rtype, oid, size, 0, side))
                del active[oid]
        else:
            continue

        validate_full(lob, prev_ts)
        prev_ts = lob.last_timestamp_ns

    # Cross-check the snapshot ordering as an independent view.
    snap = lob.get_top_n(20)
    if snap.bids.shape[0] > 1:
        assert (snap.bids[:-1, 0] > snap.bids[1:, 0]).all()
    if snap.asks.shape[0] > 1:
        assert (snap.asks[:-1, 0] < snap.asks[1:, 0]).all()
    if snap.bids.shape[0] and snap.asks.shape[0]:
        assert snap.best_bid < snap.best_ask


def test_price_time_priority_fifo() -> None:
    """First order at a price level must sit at the head of the queue."""
    lob = LimitOrderBook(strict=True)
    lob.apply(make_order(order_id=1, price=1_000_000, size=50, side=SIDE_BID))
    lob.apply(make_order(order_id=2, price=1_000_000, size=30, side=SIDE_BID))
    level = lob.bid_levels[1_000_000]
    assert level.orders.head is not None
    assert level.orders.head.value.order_id == 1
    assert level.orders.tail is not None
    assert level.orders.tail.value.order_id == 2


def test_cancel_removes_correct_order() -> None:
    """Cancelling order 2 must not disturb order 1."""
    lob = LimitOrderBook(strict=True)
    lob.apply(make_order(order_id=1, price=1_000_000, size=50, side=SIDE_BID))
    lob.apply(make_order(order_id=2, price=1_000_000, size=30, side=SIDE_BID))
    lob.apply(OrderMessage(3, MSG_CANCEL_FULL, 2, 0, 1_000_000, SIDE_BID))
    level = lob.bid_levels[1_000_000]
    assert level.total_size == 50
    assert level.order_count == 1
    assert 2 not in lob.order_map
    assert 1 in lob.order_map


def test_partial_execution_reduces_size() -> None:
    """An execution smaller than the resting size reduces it and keeps the order."""
    lob = LimitOrderBook(strict=True)
    lob.apply(make_order(order_id=1, price=1_000_000, size=100, side=SIDE_ASK))
    lob.apply(OrderMessage(2, MSG_EXECUTE, 1, 40, 1_000_000, SIDE_ASK))
    level = lob.ask_levels[1_000_000]
    assert level.total_size == 60
    assert level.order_count == 1
    validate_full(lob)


def test_execution_clearing_order_removes_level() -> None:
    """An execution that clears the only order empties and drops the level."""
    lob = LimitOrderBook(strict=True)
    lob.apply(make_order(order_id=1, price=1_000_000, size=100, side=SIDE_ASK))
    lob.apply(OrderMessage(2, MSG_EXECUTE, 1, 100, 1_000_000, SIDE_ASK))
    assert 1_000_000 not in lob.ask_levels
    assert len(lob) == 0
    assert lob.best_ask() is None


def test_multi_level_best_prices() -> None:
    """Best bid is the highest bid price; best ask the lowest ask price."""
    lob = LimitOrderBook(strict=True)
    lob.apply(make_order(1, 999_000, 10, SIDE_BID))
    lob.apply(make_order(2, 1_000_000, 10, SIDE_BID))
    lob.apply(make_order(3, 1_001_000, 10, SIDE_ASK))
    lob.apply(make_order(4, 1_002_000, 10, SIDE_ASK))
    assert lob.best_bid() == 1_000_000
    assert lob.best_ask() == 1_001_000
    snap = lob.get_top_n(20)
    assert snap.best_bid < snap.best_ask
