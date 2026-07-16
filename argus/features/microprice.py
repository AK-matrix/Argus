"""Micro-price, spread, and order-book imbalance features.

Micro-price (Stoikov 2018): the size-weighted mid that leans toward the heavier
side, a better short-horizon predictor than the raw mid:

    micro = (V_ask * P_bid + V_bid * P_ask) / (V_bid + V_ask)

All three computers degrade gracefully to a finite value when a side is missing
so the feature stream never emits NaN/inf (a Phase 2 gate requirement).
"""

from __future__ import annotations

import numpy as np

from argus.constants import (
    BPS_SCALE,
    QUEUE_IMBALANCE_LEVELS,
    VOLUME_IMBALANCE_LEVELS,
)
from argus.lob.models import COL_COUNT, COL_SIZE, LOBSnapshot


class MicropriceComputer:
    """Stoikov micro-price with a last-valid fallback."""

    __slots__ = ("_last",)

    def __init__(self) -> None:
        self._last = 0.0

    def update(self, snapshot: LOBSnapshot) -> float:
        if snapshot.bids.shape[0] and snapshot.asks.shape[0]:
            p_bid, v_bid = snapshot.best_bid, float(snapshot.bids[0, COL_SIZE])
            p_ask, v_ask = snapshot.best_ask, float(snapshot.asks[0, COL_SIZE])
            denom = v_bid + v_ask
            if denom > 0:
                self._last = (v_ask * p_bid + v_bid * p_ask) / denom
            else:
                self._last = 0.5 * (p_bid + p_ask)
        elif snapshot.bids.shape[0]:
            self._last = snapshot.best_bid
        elif snapshot.asks.shape[0]:
            self._last = snapshot.best_ask
        # else: keep previous value (one-sided-empty book at session start).
        return self._last


def spread_bps(snapshot: LOBSnapshot) -> float:
    """Bid-ask spread in basis points, ``0.0`` when a side is missing."""
    mid = snapshot.mid_price
    if np.isnan(mid) or mid <= 0:
        return 0.0
    return snapshot.spread / mid * BPS_SCALE


def _imbalance(bid_agg: float, ask_agg: float) -> float:
    """Signed imbalance in [-1, 1]; ``0.0`` when both sides are empty."""
    denom = bid_agg + ask_agg
    return (bid_agg - ask_agg) / denom if denom > 0 else 0.0


class QueueImbalanceComputer:
    """Order-count queue imbalance (ITCH-exclusive; Cont & De Larrard 2013).

    Uses the *number of resting orders* per level, not their volume — a signal
    only computable when individual orders are tracked. ``queue_imb_k`` aggregates
    order counts across the top-k levels.
    """

    def update(self, snapshot: LOBSnapshot) -> dict[int, float]:
        return {
            k: _imbalance(
                float(snapshot.bids[:k, COL_COUNT].sum()),
                float(snapshot.asks[:k, COL_COUNT].sum()),
            )
            for k in QUEUE_IMBALANCE_LEVELS
        }


class VolumeImbalanceComputer:
    """Volume (share-size) imbalance across the top-k levels."""

    def update(self, snapshot: LOBSnapshot) -> dict[int, float]:
        return {
            k: _imbalance(
                float(snapshot.bids[:k, COL_SIZE].sum()),
                float(snapshot.asks[:k, COL_SIZE].sum()),
            )
            for k in VOLUME_IMBALANCE_LEVELS
        }
