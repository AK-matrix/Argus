"""Trade on level-1 queue imbalance.

Cont & De Larrard (2013): the sign of the order-count imbalance at the top of
book predicts the side of the next price move. Go long when the bid queue
dominates, short when the ask queue dominates.
"""

from __future__ import annotations

from argus.backtest.strategies.base import FloatArray, Panel, threshold_positions


class QueueImbalanceStrategy:
    name = "queue_imbalance"

    def __init__(self, threshold: float = 0.3) -> None:
        self._threshold = threshold

    def generate_positions(self, panel: Panel) -> FloatArray:
        return threshold_positions(panel["queue_imb_1"], self._threshold)
