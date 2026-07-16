"""Pure-Python price-time priority limit order book.

This is the reference implementation: correct, exhaustively property-tested, and
the fallback whenever the Cython hot path (:mod:`argus.lob.lob_engine`) is not
compiled. The data structure is a true price-time priority queue:

* ``bid_levels`` / ``ask_levels`` — ``SortedDict[price -> PriceLevel]``. Bids read
  best-first by iterating in reverse (highest price); asks read best-first
  forward (lowest price). Insert/delete of a level is O(log L) in the number of
  levels.
* ``order_map`` — ``dict[order_id -> OrderRef]`` giving O(1) access to any resting
  order's list node, so cancels and executions never scan a queue.
* Each :class:`PriceLevel` holds its orders in a FIFO doubly-linked list.

Complexity per operation: add O(log L), cancel/execute O(1) amortised (plus
O(log L) only when a level empties), ``get_top_n`` O(n).
"""

from __future__ import annotations

import numpy as np
from sortedcontainers import SortedDict

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_BID,
    SNAPSHOT_LEVELS,
)
from argus.ingestion.models import OrderMessage
from argus.lob.models import (
    FloatArray,
    LOBSnapshot,
    Order,
    OrderRef,
    PriceLevel,
    price_to_dollars,
)
from argus.logging import get_logger

log = get_logger(__name__)


class UnknownOrderError(KeyError):
    """Raised when a cancel/execute references an order not in the book."""


class LimitOrderBook:
    """Reconstructs the AAPL book from a stream of :class:`OrderMessage`.

    ``strict`` controls behaviour when a cancel/execute references an unknown
    order id. Well-formed ITCH never does this, so tests run strict (any miss is
    a real bug). Bounded replays that may start mid-life of an order run
    non-strict, logging and skipping the stray event instead of aborting.
    """

    __slots__ = ("bid_levels", "ask_levels", "order_map", "last_timestamp_ns", "_strict")

    def __init__(self, strict: bool = False) -> None:
        self.bid_levels: SortedDict[int, PriceLevel] = SortedDict()
        self.ask_levels: SortedDict[int, PriceLevel] = SortedDict()
        self.order_map: dict[int, OrderRef] = {}
        self.last_timestamp_ns: int = 0
        self._strict = strict

    # ------------------------------------------------------------------ #
    # Message dispatch
    # ------------------------------------------------------------------ #
    def apply(self, msg: OrderMessage) -> None:
        """Apply one message, mutating the book in place.

        Kept separate from snapshot building: replay applies every message but
        only materialises a snapshot when a consumer needs one, so the hot path
        stays allocation-free.
        """
        mtype = msg.msg_type
        if mtype == MSG_NEW:
            self._add_order(msg)
        elif mtype == MSG_CANCEL_PARTIAL:
            self._reduce_order(msg, msg.shares)
        elif mtype == MSG_CANCEL_FULL:
            self._remove_order(msg)
        elif mtype == MSG_EXECUTE:
            self._reduce_order(msg, msg.shares)
        self.last_timestamp_ns = msg.timestamp_ns

    def apply_message(self, msg: OrderMessage) -> LOBSnapshot:
        """Apply a message and return the resulting top-N snapshot."""
        self.apply(msg)
        return self.get_top_n(SNAPSHOT_LEVELS)

    # ------------------------------------------------------------------ #
    # Handlers
    # ------------------------------------------------------------------ #
    def _levels(self, side: int) -> SortedDict[int, PriceLevel]:
        return self.bid_levels if side == SIDE_BID else self.ask_levels

    def _add_order(self, msg: OrderMessage) -> None:
        levels = self._levels(msg.side)
        level = levels.get(msg.price)
        if level is None:
            level = PriceLevel(price=msg.price)
            levels[msg.price] = level
        node = level.add(Order(msg.order_ref, msg.shares, msg.timestamp_ns))
        self.order_map[msg.order_ref] = OrderRef(msg.side, msg.price, node)

    def _reduce_order(self, msg: OrderMessage, shares: int) -> None:
        ref = self.order_map.get(msg.order_ref)
        if ref is None:
            self._on_missing(msg.order_ref)
            return
        level = self._levels(ref.side)[ref.price]
        remaining = ref.node.value.size - shares
        if remaining > 0:
            level.reduce(ref.node, shares)
        else:
            # A partial cancel/execution that clears the order removes it wholly.
            self._detach(ref)

    def _remove_order(self, msg: OrderMessage) -> None:
        ref = self.order_map.get(msg.order_ref)
        if ref is None:
            self._on_missing(msg.order_ref)
            return
        self._detach(ref)

    def _detach(self, ref: OrderRef) -> None:
        levels = self._levels(ref.side)
        level = levels[ref.price]
        level.remove(ref.node)
        if level.is_empty:
            del levels[ref.price]
        del self.order_map[ref.node.value.order_id]

    def _on_missing(self, order_id: int) -> None:
        if self._strict:
            raise UnknownOrderError(order_id)
        log.debug("unknown_order_ref", order_id=order_id)

    # ------------------------------------------------------------------ #
    # Snapshot / accessors
    # ------------------------------------------------------------------ #
    def best_bid(self) -> int | None:
        """Highest bid price (last key of the ascending bid map) or ``None``."""
        if not self.bid_levels:
            return None
        return int(self.bid_levels.keys()[-1])

    def best_ask(self) -> int | None:
        if not self.ask_levels:
            return None
        return int(self.ask_levels.keys()[0])

    def get_top_n(self, n: int = SNAPSHOT_LEVELS) -> LOBSnapshot:
        """Materialise the top ``n`` levels of each side as NumPy arrays."""
        bids = self._side_array(self.bid_levels, n, reverse=True)
        asks = self._side_array(self.ask_levels, n, reverse=False)
        return LOBSnapshot(timestamp_ns=self.last_timestamp_ns, bids=bids, asks=asks)

    @staticmethod
    def _side_array(
        levels: SortedDict[int, PriceLevel], n: int, *, reverse: bool
    ) -> FloatArray:
        count = min(n, len(levels))
        if count == 0:
            return LOBSnapshot.empty_side()
        out = np.empty((count, 4), dtype=np.float64)
        keys = levels.keys()
        # Bids: highest price first (iterate from the tail). Asks: lowest first.
        indices = range(len(keys) - 1, len(keys) - 1 - count, -1) if reverse else range(count)
        for row, idx in enumerate(indices):
            level = levels[keys[idx]]
            out[row, 0] = price_to_dollars(level.price)
            out[row, 1] = level.total_size
            out[row, 2] = level.order_count
            out[row, 3] = row
        return out

    def __len__(self) -> int:
        """Number of resting orders currently in the book."""
        return len(self.order_map)
