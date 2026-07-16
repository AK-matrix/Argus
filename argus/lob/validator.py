"""Order-book invariant checker.

The book must satisfy seven invariants (PRD 5.2). Two tiers are exposed:

* :func:`validate_cheap` — O(1): the crossed-book and timestamp checks, run after
  *every* message during replay.
* :func:`validate_full` — O(resting orders): all seven invariants, including the
  structural cross-checks between ``order_map`` and the price-level lists.

Design decision: running the full O(book-size) audit after every one of tens of
millions of messages would make replay O(N·M). The cached aggregates
(``total_size``/``order_count``) are instead maintained by construction on every
mutation and audited exhaustively (a) after every message in the Hypothesis
property tests and (b) periodically during full-data replay. This gives the same
correctness guarantee without the quadratic blow-up.

Design decision: invariant 7 is enforced as *non-decreasing* rather than
strictly increasing. Real ITCH legitimately carries multiple events at the same
nanosecond timestamp; strict monotonicity would raise on well-formed data.
"""

from __future__ import annotations

from sortedcontainers import SortedDict

from argus.constants import SIDE_ASK, SIDE_BID
from argus.lob.lob_python import LimitOrderBook
from argus.lob.models import PriceLevel


class InvariantViolationError(AssertionError):
    """Raised when a book invariant is violated. Message names the invariant."""


def validate_cheap(book: LimitOrderBook, prev_timestamp_ns: int | None = None) -> None:
    """Check the O(1) invariants: no crossed book (1) and timestamp order (7)."""
    best_bid = book.best_bid()
    best_ask = book.best_ask()
    if best_bid is not None and best_ask is not None and best_bid >= best_ask:
        raise InvariantViolationError(
            f"invariant 1 (crossed book): best_bid={best_bid} >= best_ask={best_ask}"
        )
    if prev_timestamp_ns is not None and book.last_timestamp_ns < prev_timestamp_ns:
        raise InvariantViolationError(
            f"invariant 7 (timestamp order): {book.last_timestamp_ns} < {prev_timestamp_ns}"
        )


def validate_full(book: LimitOrderBook, prev_timestamp_ns: int | None = None) -> None:
    """Check all seven invariants. O(number of resting orders)."""
    validate_cheap(book, prev_timestamp_ns)
    _check_price_monotonicity(book.bid_levels, side=SIDE_BID)
    _check_price_monotonicity(book.ask_levels, side=SIDE_ASK)

    mapped_ids: set[int] = set()
    _check_levels(book.bid_levels, side=SIDE_BID, book=book, seen=mapped_ids)
    _check_levels(book.ask_levels, side=SIDE_ASK, book=book, seen=mapped_ids)

    # Invariant 4 (reverse direction): every order_map entry lives in a level.
    stray = set(book.order_map) - mapped_ids
    if stray:
        raise InvariantViolationError(
            f"invariant 4 (order_map/DLL consistency): {len(stray)} orphaned refs"
        )


def _check_price_monotonicity(levels: SortedDict[int, PriceLevel], *, side: int) -> None:
    """Invariants 2 and 3: bid prices strictly decreasing, ask strictly increasing.

    ``SortedDict`` keeps keys strictly increasing by construction; this asserts
    there are no empty levels lingering (which would still satisfy ordering but
    violate the "levels contain orders" contract).
    """
    label = "2 (bid prices decreasing)" if side == SIDE_BID else "3 (ask prices increasing)"
    for price, level in levels.items():
        if level.order_count <= 0:
            raise InvariantViolationError(f"invariant {label}: empty level at price {price}")
        if level.price != price:
            raise InvariantViolationError(
                f"invariant {label}: level key {price} != level.price {level.price}"
            )


def _check_levels(
    levels: SortedDict[int, PriceLevel],
    *,
    side: int,
    book: LimitOrderBook,
    seen: set[int],
) -> None:
    """Invariants 4, 5, 6 for one side of the book."""
    for price, level in levels.items():
        dll_size = 0
        dll_count = 0
        for order in level.orders:
            dll_count += 1
            dll_size += order.size
            ref = book.order_map.get(order.order_id)
            if ref is None:
                raise InvariantViolationError(
                    f"invariant 4: order {order.order_id} in DLL but not order_map"
                )
            if ref.side != side or ref.price != price:
                raise InvariantViolationError(
                    f"invariant 4: order {order.order_id} ref mismatch "
                    f"(ref side/price {ref.side}/{ref.price} vs {side}/{price})"
                )
            seen.add(order.order_id)
        if level.total_size != dll_size:
            raise InvariantViolationError(
                f"invariant 5 (total_size cache): level {price} cached "
                f"{level.total_size} != actual {dll_size}"
            )
        if level.order_count != dll_count:
            raise InvariantViolationError(
                f"invariant 6 (order_count cache): level {price} cached "
                f"{level.order_count} != actual {dll_count}"
            )
