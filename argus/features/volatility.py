"""Realized volatility via EWMA of squared mid-price log-returns.

Three RiskMetrics-style decay factors (λ = 0.94/0.97/0.99) are tracked in
parallel, giving fast/medium/slow volatility estimates:

    σ²_t = λ · σ²_{t-1} + (1 - λ) · r_t²,   r_t = ln(mid_t / mid_{t-1})

The reported feature is ``σ_t = sqrt(σ²_t)``. Invalid or non-positive mids carry
the previous estimate forward so the stream never emits NaN.
"""

from __future__ import annotations

import math

from argus.constants import REALIZED_VOL_DECAYS


class RealizedVolatilityEstimator:
    """Parallel EWMA volatility estimators, one per configured decay factor."""

    __slots__ = ("_decays", "_var", "_last_mid")

    def __init__(self) -> None:
        self._decays = REALIZED_VOL_DECAYS
        self._var = [0.0] * len(REALIZED_VOL_DECAYS)
        self._last_mid: float | None = None

    def update(self, mid_price: float) -> tuple[float, ...]:
        """Feed a new mid and return volatilities for each decay factor."""
        if mid_price is None or math.isnan(mid_price) or mid_price <= 0:
            return tuple(math.sqrt(v) for v in self._var)

        if self._last_mid is not None and self._last_mid > 0:
            ret = math.log(mid_price / self._last_mid)
            ret_sq = ret * ret
            for i, lam in enumerate(self._decays):
                self._var[i] = lam * self._var[i] + (1.0 - lam) * ret_sq
        self._last_mid = mid_price
        return tuple(math.sqrt(v) for v in self._var)
