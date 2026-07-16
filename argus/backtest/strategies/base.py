"""Strategy interface and shared helpers.

A strategy maps a feature panel (a mapping of feature name -> aligned NumPy
array) to a target-position array in {-1, 0, +1}. Positions are decided using
only information available at each step; the backtester applies them to forward
returns, so there is no look-ahead inside a strategy.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Panel = dict[str, FloatArray]


@runtime_checkable
class Strategy(Protocol):
    name: str

    def generate_positions(self, panel: Panel) -> FloatArray: ...


def threshold_positions(signal: FloatArray, threshold: float) -> FloatArray:
    """+1 above ``threshold``, -1 below ``-threshold``, 0 in the dead zone."""
    return np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))
