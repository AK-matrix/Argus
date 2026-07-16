"""Fade extreme micro-price deviations from VWAP (mean reversion).

When the micro-price runs far above its recent VWAP the move is faded (short),
and vice versa, betting on short-horizon reversion toward the volume-weighted
level.
"""

from __future__ import annotations

import numpy as np

from argus.backtest.strategies.base import FloatArray, Panel, threshold_positions


class MicroPriceReversionStrategy:
    name = "microprice_reversion"

    def __init__(self, threshold_bps: float = 2.0) -> None:
        self._threshold = threshold_bps / 10_000.0

    def generate_positions(self, panel: Panel) -> FloatArray:
        vwap = panel["vwap_10s"]
        deviation = np.where(vwap > 0, (panel["micro_price"] - vwap) / vwap, 0.0)
        # Reversion: fade the deviation, so negate the threshold signal.
        return -threshold_positions(deviation, self._threshold)
