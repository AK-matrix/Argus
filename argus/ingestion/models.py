"""Normalised order-message model shared across ingestion and the LOB engine."""

from __future__ import annotations

from dataclasses import dataclass

from argus.constants import ITCH_PRICE_SCALE, SIDE_BID


@dataclass(slots=True)
class OrderMessage:
    """A single normalised order-book event.

    ITCH's many message types are projected onto four pipeline types
    (``MSG_NEW``/``MSG_CANCEL_PARTIAL``/``MSG_CANCEL_FULL``/``MSG_EXECUTE``) so
    the LOB engine dispatches on a tiny closed set. ``price`` stays an integer in
    $0.0001 units (as on the wire) to keep the hot path allocation- and
    float-free; convert to dollars only at the presentation boundary.

    ``slots=True`` (not ``frozen``) is deliberate: the parser emits tens of
    millions of these and frozen dataclasses pay an ``object.__setattr__`` cost
    per field on construction.
    """

    timestamp_ns: int
    msg_type: int
    order_ref: int
    shares: int
    price: int
    side: int
    symbol: str = "AAPL"

    @property
    def price_dollars(self) -> float:
        """Price in dollars (wire integer divided by the ITCH price scale)."""
        return self.price / ITCH_PRICE_SCALE

    @property
    def is_bid(self) -> bool:
        return self.side == SIDE_BID
