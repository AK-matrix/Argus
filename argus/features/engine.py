"""Feature computation engine — orchestrates all per-event signals.

Given the message just applied and the resulting snapshot, it drives every
stateful computer and assembles a :class:`FeatureTick`. Each computer keeps its
own O(1) recursive state, so the engine is a single forward pass over the event
stream with no look-ahead.
"""

from __future__ import annotations

import numpy as np

from argus.constants import (
    DEEPLOB_FEATURES_PER_LEVEL,
    DEEPLOB_LEVELS,
    ITCH_PRICE_SCALE,
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
)
from argus.features.hawkes import HawkesEstimator
from argus.features.microprice import (
    MicropriceComputer,
    QueueImbalanceComputer,
    VolumeImbalanceComputer,
    spread_bps,
)
from argus.features.models import FeatureTick
from argus.features.ofi import DecomposedOFIComputer, OFIComputer
from argus.features.volatility import RealizedVolatilityEstimator
from argus.features.vwap import StreamingVWAP
from argus.ingestion.models import OrderMessage
from argus.lob.models import COL_PRICE, COL_SIZE, FloatArray, LOBSnapshot


class FeatureComputationEngine:
    """Stateful engine producing one :class:`FeatureTick` per applied message."""

    def __init__(self, symbol: str = "AAPL") -> None:
        self._symbol = symbol
        self._ofi = OFIComputer()
        self._decomposed = DecomposedOFIComputer()
        self._microprice = MicropriceComputer()
        self._queue_imb = QueueImbalanceComputer()
        self._vol_imb = VolumeImbalanceComputer()
        self._realized_vol = RealizedVolatilityEstimator()
        self._vwap = StreamingVWAP()
        self._hawkes_all = HawkesEstimator()
        self._hawkes_new = HawkesEstimator()
        self._hawkes_cancel = HawkesEstimator()

    def update(self, msg: OrderMessage, snapshot: LOBSnapshot) -> FeatureTick:
        ts = msg.timestamp_ns
        mid = snapshot.mid_price
        mid_safe = mid if not np.isnan(mid) else 0.0

        depths = self._ofi.update(snapshot)
        ofi_new, ofi_cancel, ofi_exec = self._decomposed.decompose(
            depths[self._decomposed.reference_level], msg.msg_type
        )

        queue = self._queue_imb.update(snapshot)
        volume = self._vol_imb.update(snapshot)
        rv94, rv97, rv99 = self._realized_vol.update(mid_safe)

        hawkes_all = self._hawkes_all.update(ts)
        hawkes_new = (
            self._hawkes_new.update(ts) if msg.msg_type == MSG_NEW else self._hawkes_new.intensity()
        )
        is_cancel = msg.msg_type in (MSG_CANCEL_PARTIAL, MSG_CANCEL_FULL)
        hawkes_cancel = (
            self._hawkes_cancel.update(ts) if is_cancel else self._hawkes_cancel.intensity()
        )

        if msg.msg_type == MSG_EXECUTE:
            self._vwap.add_trade(ts, msg.price / ITCH_PRICE_SCALE, float(msg.shares))
        vwap_1s, vwap_10s, vwap_60s = self._vwap.values(ts, mid_safe)

        return FeatureTick(
            symbol=self._symbol,
            timestamp_ns=ts,
            msg_type=msg.msg_type,
            mid_price=mid_safe,
            micro_price=self._microprice.update(snapshot),
            spread_bps=spread_bps(snapshot),
            ofi_5=depths[5],
            ofi_10=depths[10],
            ofi_20=depths[20],
            ofi_new=ofi_new,
            ofi_cancel=ofi_cancel,
            ofi_exec=ofi_exec,
            queue_imb_1=queue[1],
            queue_imb_5=queue[5],
            queue_imb_10=queue[10],
            vol_imb_5=volume[5],
            vol_imb_10=volume[10],
            realized_vol_94=rv94,
            realized_vol_97=rv97,
            realized_vol_99=rv99,
            hawkes_intensity=hawkes_all,
            hawkes_intensity_new=hawkes_new,
            hawkes_intensity_cancel=hawkes_cancel,
            vwap_1s=vwap_1s,
            vwap_10s=vwap_10s,
            vwap_60s=vwap_60s,
            lob_levels_10=_depth_matrix(snapshot),
        )


def _depth_matrix(snapshot: LOBSnapshot) -> FloatArray:
    """Build the ``(10, 4)`` ``[bid_p, bid_v, ask_p, ask_v]`` matrix for DeepLOB."""
    out = np.zeros((DEEPLOB_LEVELS, DEEPLOB_FEATURES_PER_LEVEL), dtype=np.float64)
    n_bid = min(DEEPLOB_LEVELS, snapshot.bids.shape[0])
    n_ask = min(DEEPLOB_LEVELS, snapshot.asks.shape[0])
    if n_bid:
        out[:n_bid, 0] = snapshot.bids[:n_bid, COL_PRICE]
        out[:n_bid, 1] = snapshot.bids[:n_bid, COL_SIZE]
    if n_ask:
        out[:n_ask, 2] = snapshot.asks[:n_ask, COL_PRICE]
        out[:n_ask, 3] = snapshot.asks[:n_ask, COL_SIZE]
    return out
