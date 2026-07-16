"""Tests for the ITCH-exclusive order-count queue imbalance feature."""

from __future__ import annotations

from argus.constants import MSG_NEW, SIDE_ASK, SIDE_BID
from argus.features.microprice import QueueImbalanceComputer
from argus.ingestion.models import OrderMessage
from argus.lob.lob_python import LimitOrderBook


def _book_with(bid_orders: int, ask_orders: int) -> LimitOrderBook:
    lob = LimitOrderBook()
    oid = 0
    for _ in range(bid_orders):
        oid += 1
        lob.apply(OrderMessage(1, MSG_NEW, oid, 100, 1_000_000, SIDE_BID))
    for _ in range(ask_orders):
        oid += 1
        lob.apply(OrderMessage(1, MSG_NEW, oid, 100, 1_000_100, SIDE_ASK))
    return lob


def test_balanced_book_zero_imbalance() -> None:
    snap = _book_with(3, 3).get_top_n(20)
    assert QueueImbalanceComputer().update(snap)[1] == 0.0


def test_bid_heavy_positive() -> None:
    snap = _book_with(5, 1).get_top_n(20)
    qi = QueueImbalanceComputer().update(snap)[1]
    assert qi == (5 - 1) / (5 + 1)


def test_ask_heavy_negative() -> None:
    snap = _book_with(1, 4).get_top_n(20)
    assert QueueImbalanceComputer().update(snap)[1] < 0


def test_uses_order_count_not_volume() -> None:
    """Imbalance reflects order *count*, independent of per-order size."""
    lob = LimitOrderBook()
    # One large bid order vs two small ask orders: count favours the ask side.
    lob.apply(OrderMessage(1, MSG_NEW, 1, 10_000, 1_000_000, SIDE_BID))
    lob.apply(OrderMessage(1, MSG_NEW, 2, 1, 1_000_100, SIDE_ASK))
    lob.apply(OrderMessage(1, MSG_NEW, 3, 1, 1_000_100, SIDE_ASK))
    qi = QueueImbalanceComputer().update(lob.get_top_n(20))[1]
    assert qi == (1 - 2) / (1 + 2)
