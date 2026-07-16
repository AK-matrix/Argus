"""Event-time backtester with an individual-order fill model.

Standard bar backtests assume you transact your full size at bar close. With
order-level ITCH data we know the resting size at each level, so we can model a
realistic partial fill: an intended position change is only filled in proportion
to the liquidity actually available that step (``fill_ratio in [0, 1]``, e.g.
``our_size / level_size`` or the queue-ahead depletion fraction). Unfilled size
carries no return and pays no cost — a materially more honest fill assumption
than any bar-close backtest.
"""

from __future__ import annotations

import numpy as np

from argus.backtest.backtester import VectorizedBacktester
from argus.backtest.cost_model import FloatArray


class EventTimeBacktester(VectorizedBacktester):
    """Backtester that applies a per-step fill ratio to position changes."""

    def strategy_returns_with_fills(
        self, positions: FloatArray, returns: FloatArray, fill_ratio: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Return ``(net_returns, realised_positions)`` under partial fills.

        Each intended change is scaled by ``fill_ratio``; the realised position is
        the running sum of filled changes, and both the return attribution and the
        turnover cost use the actually-filled amounts.
        """
        positions = np.asarray(positions, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64)
        fill_ratio = np.clip(np.asarray(fill_ratio, dtype=np.float64), 0.0, 1.0)

        intended_changes = np.diff(positions, prepend=0.0)
        filled_changes = intended_changes * fill_ratio
        realised = np.cumsum(filled_changes)

        costs = self._cost.cost(filled_changes)
        net = realised * returns - costs
        return net, realised
