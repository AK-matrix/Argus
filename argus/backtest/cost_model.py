"""Almgren-Chriss transaction cost model.

Trading a position change ``Δq`` incurs two costs (Almgren & Chriss 2000):

* a fixed spread cost — crossing half the bid-ask spread per unit traded, and
* a temporary market-impact cost linear in the traded rate — ``eta · Δq`` per
  unit, capturing the price concession for demanding liquidity.

Costs are expressed as a fraction of notional so they subtract directly from
per-period returns.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class AlmgrenChrissCost:
    """Linear temporary-impact + half-spread cost per unit of position change."""

    __slots__ = ("_half_spread", "_eta")

    def __init__(self, half_spread_bps: float = 0.5, impact_eta_bps: float = 0.1) -> None:
        # Stored in fractional (not bps) units for direct return arithmetic.
        self._half_spread = half_spread_bps / 10_000.0
        self._eta = impact_eta_bps / 10_000.0

    def cost(self, position_change: FloatArray) -> FloatArray:
        """Per-period cost fraction for an array of position changes."""
        traded = np.abs(position_change)
        return cast(FloatArray, self._half_spread * traded + self._eta * traded * traded)
