"""Data structures for the reconstructed limit order book."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from argus.constants import ITCH_PRICE_SCALE
from argus.lob.dll import DLLNode, DoublyLinkedList

FloatArray = npt.NDArray[np.float64]


@dataclass(slots=True)
class Order:
    """A single resting order. ``size`` shrinks on partial cancel/execution."""

    order_id: int
    size: int
    timestamp_ns: int


@dataclass(slots=True)
class PriceLevel:
    """One price point holding its orders in FIFO priority.

    ``total_size`` and ``order_count`` are cached aggregates maintained on every
    mutation so that snapshot building and queue-imbalance features never re-sum
    the list (invariants 5 and 6 assert this cache stays exact).
    """

    price: int
    total_size: int = 0
    order_count: int = 0
    orders: DoublyLinkedList[Order] = field(default_factory=DoublyLinkedList)

    def add(self, order: Order) -> DLLNode[Order]:
        node = self.orders.append(order)
        self.total_size += order.size
        self.order_count += 1
        return node

    def reduce(self, node: DLLNode[Order], shares: int) -> None:
        """Shrink an order by ``shares`` (partial cancel / partial execution)."""
        node.value.size -= shares
        self.total_size -= shares

    def remove(self, node: DLLNode[Order]) -> None:
        self.total_size -= node.value.size
        self.order_count -= 1
        self.orders.remove(node)

    @property
    def is_empty(self) -> bool:
        return self.order_count == 0


@dataclass(slots=True)
class OrderRef:
    """Locator stored in the book's ``order_map`` for O(1) cancel/execute.

    Holds the side and price needed to find the owning :class:`PriceLevel` plus a
    direct pointer to the order's list node, so removal never scans.
    """

    side: int
    price: int
    node: DLLNode[Order]


# Snapshot array column indices: [price_dollars, size, order_count, level_index].
COL_PRICE = 0
COL_SIZE = 1
COL_COUNT = 2
COL_LEVEL = 3
_SNAPSHOT_COLS = 4


@dataclass(slots=True)
class LOBSnapshot:
    """Top-N view of the book as dense NumPy arrays.

    ``bids`` are ordered by descending price (best first), ``asks`` by ascending
    price. Each row is ``[price_dollars, size, order_count, level_index]``. Arrays
    may have fewer than N rows early in the session before the book fills.
    """

    timestamp_ns: int
    bids: FloatArray
    asks: FloatArray

    @property
    def best_bid(self) -> float:
        return float(self.bids[0, COL_PRICE]) if self.bids.shape[0] else float("nan")

    @property
    def best_ask(self) -> float:
        return float(self.asks[0, COL_PRICE]) if self.asks.shape[0] else float("nan")

    @property
    def mid_price(self) -> float:
        if self.bids.shape[0] and self.asks.shape[0]:
            return 0.5 * (self.best_bid + self.best_ask)
        return float("nan")

    @property
    def spread(self) -> float:
        if self.bids.shape[0] and self.asks.shape[0]:
            return self.best_ask - self.best_bid
        return float("nan")

    @staticmethod
    def empty_side() -> FloatArray:
        """A zero-row snapshot side array with the correct column width."""
        return np.empty((0, _SNAPSHOT_COLS), dtype=np.float64)


def price_to_dollars(price: int) -> float:
    """Convert a wire-integer price to dollars."""
    return price / ITCH_PRICE_SCALE
