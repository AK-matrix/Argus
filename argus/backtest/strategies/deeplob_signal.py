"""Trade on DeepLOB predictions above a confidence floor.

Take a directional position only when the model's dominant class probability
clears ``confidence`` — otherwise stay flat. This filters low-conviction signals
where up/flat/down probabilities are near-uniform.
"""

from __future__ import annotations

import numpy as np

from argus.backtest.strategies.base import FloatArray, Panel


class DeepLOBStrategy:
    name = "deeplob_signal"

    def __init__(self, confidence: float = 0.6) -> None:
        self._confidence = confidence

    def generate_positions(self, panel: Panel) -> FloatArray:
        up, down = panel["pred_up"], panel["pred_down"]
        long_signal = (up > self._confidence) & (up > down)
        short_signal = (down > self._confidence) & (down > up)
        return np.where(long_signal, 1.0, np.where(short_signal, -1.0, 0.0))
