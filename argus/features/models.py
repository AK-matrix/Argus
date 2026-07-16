"""Feature output model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from argus.constants import DEEPLOB_FEATURES_PER_LEVEL, DEEPLOB_LEVELS
from argus.lob.models import FloatArray


@dataclass(slots=True)
class FeatureTick:
    """One feature vector emitted per order-book event.

    ``lob_levels_10`` is the ``(10, 4)`` ``[bid_price, bid_size, ask_price,
    ask_size]`` matrix the DeepLOB window buffer consumes; the ``pred_*`` fields
    are populated downstream by the inference engine and default to zero until
    then.
    """

    symbol: str
    timestamp_ns: int
    msg_type: int
    # Price
    mid_price: float
    micro_price: float
    spread_bps: float
    # OFI (multi-level) + decomposition (ITCH-exclusive)
    ofi_5: float
    ofi_10: float
    ofi_20: float
    ofi_new: float
    ofi_cancel: float
    ofi_exec: float
    # Queue imbalance (order-count, ITCH-exclusive)
    queue_imb_1: float
    queue_imb_5: float
    queue_imb_10: float
    # Volume imbalance
    vol_imb_5: float
    vol_imb_10: float
    # Realized volatility (EWMA, three decays)
    realized_vol_94: float
    realized_vol_97: float
    realized_vol_99: float
    # Hawkes intensities
    hawkes_intensity: float
    hawkes_intensity_new: float
    hawkes_intensity_cancel: float
    # VWAP (rolling windows)
    vwap_1s: float
    vwap_10s: float
    vwap_60s: float
    # LOB depth for ML
    lob_levels_10: FloatArray = field(
        default_factory=lambda: np.zeros(
            (DEEPLOB_LEVELS, DEEPLOB_FEATURES_PER_LEVEL), dtype=np.float64
        )
    )
    # ML predictions (filled by the inference layer)
    pred_up: float = 0.0
    pred_flat: float = 0.0
    pred_down: float = 0.0

    def to_mapping(self) -> dict[str, object]:
        """Flatten to a msgpack-friendly mapping for Redis Streams.

        The LOB matrix is carried as a nested list of floats; every scalar is a
        native ``float``/``int`` so the payload survives a serialization round
        trip without NumPy types.
        """
        return {
            "symbol": self.symbol,
            "timestamp_ns": self.timestamp_ns,
            "msg_type": self.msg_type,
            "mid_price": self.mid_price,
            "micro_price": self.micro_price,
            "spread_bps": self.spread_bps,
            "ofi_5": self.ofi_5,
            "ofi_10": self.ofi_10,
            "ofi_20": self.ofi_20,
            "ofi_new": self.ofi_new,
            "ofi_cancel": self.ofi_cancel,
            "ofi_exec": self.ofi_exec,
            "queue_imb_1": self.queue_imb_1,
            "queue_imb_5": self.queue_imb_5,
            "queue_imb_10": self.queue_imb_10,
            "vol_imb_5": self.vol_imb_5,
            "vol_imb_10": self.vol_imb_10,
            "realized_vol_94": self.realized_vol_94,
            "realized_vol_97": self.realized_vol_97,
            "realized_vol_99": self.realized_vol_99,
            "hawkes_intensity": self.hawkes_intensity,
            "hawkes_intensity_new": self.hawkes_intensity_new,
            "hawkes_intensity_cancel": self.hawkes_intensity_cancel,
            "vwap_1s": self.vwap_1s,
            "vwap_10s": self.vwap_10s,
            "vwap_60s": self.vwap_60s,
            "lob_levels_10": self.lob_levels_10.tolist(),
            "pred_up": self.pred_up,
            "pred_flat": self.pred_flat,
            "pred_down": self.pred_down,
        }
