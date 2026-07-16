"""Trade on decomposed execution-driven order flow imbalance.

Cont et al.'s extension finds ``OFI_exec`` — the OFI component from executions —
the strongest short-horizon price predictor. This strategy goes long when
execution flow is strongly positive and short when strongly negative.
"""

from __future__ import annotations

from argus.backtest.strategies.base import FloatArray, Panel, threshold_positions


class OFISignalStrategy:
    name = "ofi_signal"

    def __init__(self, threshold: float = 5.0) -> None:
        self._threshold = threshold

    def generate_positions(self, panel: Panel) -> FloatArray:
        return threshold_positions(panel["ofi_exec"], self._threshold)
