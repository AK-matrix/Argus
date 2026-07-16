"""Hawkes-process intensity via the O(1) recursive estimator.

For an exponential-kernel Hawkes process
``λ(t) = μ + Σ_{t_i < t} α · exp(-β (t - t_i))`` the self-excitation sum can be
tracked with a single recurrence (Bacry, Mastromatteo & Muzy 2015): keeping
``R`` such that at event ``n``

    R_n = exp(-β · Δt) · R_{n-1} + 1

the intensity immediately after the event is ``λ = μ + α · R_n``. This updates in
O(1) per event with no history retained.

A univariate estimator is fitted per event stream: one over *all* events, one
over new-order arrivals, and one over cancellations — a lightweight multivariate
decomposition of market activity into quiet / normal / burst regimes. Every
``HAWKES_REFIT_WINDOW`` events ``α`` is refit by method of moments against the
realised event rate on the rolling window (the branching-ratio update), which is
the O(1) online stand-in for a full background-thread MLE.
"""

from __future__ import annotations

import math
from collections import deque

from argus.constants import (
    HAWKES_ALPHA,
    HAWKES_BETA,
    HAWKES_MU,
    HAWKES_REFIT_WINDOW,
    NS_PER_SECOND,
)


class HawkesEstimator:
    """Recursive exponential-kernel Hawkes intensity for one event stream."""

    __slots__ = ("_mu", "_alpha", "_beta", "_r", "_last_ns", "_recent", "_since_refit")

    def __init__(
        self,
        mu: float = HAWKES_MU,
        alpha: float = HAWKES_ALPHA,
        beta: float = HAWKES_BETA,
    ) -> None:
        self._mu = mu
        self._alpha = alpha
        self._beta = beta
        self._r = 0.0
        self._last_ns: int | None = None
        self._recent: deque[int] = deque(maxlen=HAWKES_REFIT_WINDOW)
        self._since_refit = 0

    def update(self, timestamp_ns: int) -> float:
        """Register an event at ``timestamp_ns`` and return the new intensity."""
        if self._last_ns is None:
            self._r = 1.0
        else:
            dt = max(timestamp_ns - self._last_ns, 0) / NS_PER_SECOND
            self._r = math.exp(-self._beta * dt) * self._r + 1.0
        self._last_ns = timestamp_ns

        self._recent.append(timestamp_ns)
        self._since_refit += 1
        if self._since_refit >= HAWKES_REFIT_WINDOW:
            self._refit()
            self._since_refit = 0

        return self._mu + self._alpha * self._r

    def intensity(self) -> float:
        """Current intensity without registering a new event."""
        return self._mu + self._alpha * self._r

    def _refit(self) -> None:
        """Method-of-moments α update from the realised rate on the window.

        The empirical rate over the window pins the stationary intensity
        ``μ / (1 - α/β)``; solving for the branching ratio ``n = α/β`` and
        clamping to ``[0, 0.99)`` for stability yields the refit ``α``.
        """
        if len(self._recent) < 2:
            return
        span_s = (self._recent[-1] - self._recent[0]) / NS_PER_SECOND
        if span_s <= 0:
            return
        empirical_rate = len(self._recent) / span_s
        if empirical_rate <= self._mu:
            return
        branching = 1.0 - self._mu / empirical_rate
        branching = min(max(branching, 0.0), 0.99)
        self._alpha = branching * self._beta
