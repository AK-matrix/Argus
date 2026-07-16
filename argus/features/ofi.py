"""Order Flow Imbalance — multi-level and cause-decomposed.

OFI (Cont, Kukanov & Stoikov 2014) measures net order-book pressure between two
consecutive states. For each level rank ``i`` the per-side flow is

    bid_flow_i = +V_bid_i^t                    if P_bid_i^t > P_bid_i^{t-1}
                 +(V_bid_i^t - V_bid_i^{t-1})  if P_bid_i^t = P_bid_i^{t-1}
                 -V_bid_i^{t-1}                if P_bid_i^t < P_bid_i^{t-1}

with the mirror image for the ask side, and OFI_i = bid_flow_i - ask_flow_i. The
increment is summed over the top-5/10/20 ranks. Everything is vectorized over the
level axis with ``np.where`` — no Python loop over levels.

Decomposed OFI (ITCH-exclusive): because every event carries its ITCH message
type, the single-event OFI increment (taken at the top-10 reference depth) is
attributed entirely to its cause — new order, cancellation, or execution — so
that ``ofi_new + ofi_cancel + ofi_exec`` reproduces ``ofi_10`` exactly. This
decomposition is impossible on aggregated (price-level-diff) feeds.
"""

from __future__ import annotations

from typing import cast

import numpy as np

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
    OFI_LEVELS,
)
from argus.lob.models import COL_PRICE, COL_SIZE, FloatArray, LOBSnapshot

_DECOMP_REFERENCE_LEVEL = 10  # depth at which decomposed OFI is measured.


def _aligned(side: FloatArray, depth: int) -> tuple[FloatArray, FloatArray]:
    """Return length-``depth`` price and size vectors, zero-padded past the book."""
    prices = np.zeros(depth, dtype=np.float64)
    sizes = np.zeros(depth, dtype=np.float64)
    rows = min(depth, side.shape[0])
    if rows:
        prices[:rows] = side[:rows, COL_PRICE]
        sizes[:rows] = side[:rows, COL_SIZE]
    return prices, sizes


def _side_flow(
    price_now: FloatArray,
    size_now: FloatArray,
    price_prev: FloatArray,
    size_prev: FloatArray,
    *,
    is_bid: bool,
) -> FloatArray:
    """Per-level flow contribution for one side (vectorized over ranks)."""
    if is_bid:
        up = price_now > price_prev
        down = price_now < price_prev
    else:
        # For asks the roles of up/down invert: a *lower* ask adds liquidity.
        up = price_now < price_prev
        down = price_now > price_prev
    same = price_now == price_prev
    flow = (
        np.where(up, size_now, 0.0)
        + np.where(same, size_now - size_prev, 0.0)
        - np.where(down, size_prev, 0.0)
    )
    return cast(FloatArray, flow)


class OFIComputer:
    """Stateful multi-level OFI: holds the previous snapshot between events."""

    _max_depth: int
    _prev_bid_p: FloatArray
    _prev_bid_v: FloatArray
    _prev_ask_p: FloatArray
    _prev_ask_v: FloatArray

    __slots__ = ("_max_depth", "_prev_bid_p", "_prev_bid_v", "_prev_ask_p", "_prev_ask_v")

    def __init__(self) -> None:
        self._max_depth = max(OFI_LEVELS)
        self._prev_bid_p = np.zeros(self._max_depth)
        self._prev_bid_v = np.zeros(self._max_depth)
        self._prev_ask_p = np.zeros(self._max_depth)
        self._prev_ask_v = np.zeros(self._max_depth)

    def update(self, snapshot: LOBSnapshot) -> dict[int, float]:
        """Return cumulative-per-event OFI at each configured depth.

        The first call establishes the baseline and returns zeros (no previous
        state to difference against).
        """
        bid_p, bid_v = _aligned(snapshot.bids, self._max_depth)
        ask_p, ask_v = _aligned(snapshot.asks, self._max_depth)

        bid_flow = _side_flow(bid_p, bid_v, self._prev_bid_p, self._prev_bid_v, is_bid=True)
        ask_flow = _side_flow(ask_p, ask_v, self._prev_ask_p, self._prev_ask_v, is_bid=False)
        ofi_per_level = bid_flow - ask_flow

        cumulative = np.cumsum(ofi_per_level)
        out = {depth: float(cumulative[depth - 1]) for depth in OFI_LEVELS}

        self._prev_bid_p, self._prev_bid_v = bid_p, bid_v
        self._prev_ask_p, self._prev_ask_v = ask_p, ask_v
        return out


class DecomposedOFIComputer:
    """Attributes an event's reference-depth OFI increment to its cause.

    Stateless by design: it consumes the top-10 OFI increment already produced by
    a shared :class:`OFIComputer` rather than differencing snapshots a second
    time, guaranteeing the decomposition sums to exactly that increment.
    """

    reference_level = _DECOMP_REFERENCE_LEVEL

    @staticmethod
    def decompose(ofi_reference: float, msg_type: int) -> tuple[float, float, float]:
        """Return ``(ofi_new, ofi_cancel, ofi_exec)``; exactly one is non-zero."""
        ofi_new = ofi_reference if msg_type == MSG_NEW else 0.0
        ofi_cancel = (
            ofi_reference if msg_type in (MSG_CANCEL_PARTIAL, MSG_CANCEL_FULL) else 0.0
        )
        ofi_exec = ofi_reference if msg_type == MSG_EXECUTE else 0.0
        return ofi_new, ofi_cancel, ofi_exec
