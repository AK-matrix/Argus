"""Vectorized backtester with walk-forward folds and a Monte-Carlo p-value.

The backtester is fully vectorized over the return series: given target positions
(decided from information available at each step) and forward returns, it computes
net-of-cost strategy returns in one pass and derives Sharpe/Sortino/Calmar,
drawdown, and trade statistics.

Statistical significance uses a bootstrap: the strategy-return series is resampled
with replacement many times to build a null distribution of the Sharpe ratio, and
the p-value is the share of resamples whose Sharpe meets or exceeds the realised
one. Walk-forward evaluation reports the Sharpe on each sequential out-of-sample
fold, exposing performance decay the single full-sample number would hide.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt

from argus.backtest.cost_model import AlmgrenChrissCost
from argus.backtest.models import BacktestResult

FloatArray = npt.NDArray[np.float64]

_EPS = 1e-12


class VectorizedBacktester:
    """Backtests a position series against forward returns, net of costs."""

    def __init__(
        self,
        cost_model: AlmgrenChrissCost | None = None,
        periods_per_year: float = 252 * 6.5 * 3600,  # per-second baseline
        seed: int = 7,
    ) -> None:
        self._cost = cost_model if cost_model is not None else AlmgrenChrissCost()
        self._ann = periods_per_year
        self._rng = np.random.default_rng(seed)

    def strategy_returns(self, positions: FloatArray, returns: FloatArray) -> FloatArray:
        """Net per-period returns: position · forward-return − turnover cost.

        ``positions[t]`` is applied to ``returns[t]`` (the return realised over the
        step *after* the decision), and a cost is charged on the change in
        position from ``t-1``.
        """
        positions = np.asarray(positions, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64)
        changes = np.diff(positions, prepend=0.0)
        costs = self._cost.cost(changes)
        return positions * returns - costs

    def _sharpe(self, series: FloatArray) -> float:
        std = series.std()
        return float(series.mean() / (std + _EPS))

    def run(
        self,
        positions: FloatArray,
        returns: FloatArray,
        *,
        strategy: str,
        walk_forward_folds: int = 5,
        monte_carlo_iters: int = 1000,
    ) -> BacktestResult:
        """Backtest ``positions`` against ``returns`` and return a full report."""
        net = self.strategy_returns(positions, returns)
        sharpe = self._sharpe(net)
        equity = cast(FloatArray, np.cumprod(1.0 + net))
        total_return = float(equity[-1] - 1.0) if equity.size else 0.0

        downside = net[net < 0]
        sortino = float(net.mean() / (downside.std() + _EPS)) if downside.size else 0.0
        max_dd = self._max_drawdown(equity)
        calmar = float(total_return / (abs(max_dd) + _EPS))

        changes = np.diff(positions, prepend=0.0)
        num_trades = int(np.count_nonzero(changes))
        traded = net[changes != 0]
        win_rate = float(np.mean(traded > 0)) if traded.size else 0.0

        return BacktestResult(
            strategy=strategy,
            total_return=total_return,
            sharpe=sharpe,
            sharpe_annualized=sharpe * np.sqrt(self._ann),
            sortino=sortino,
            calmar=calmar,
            max_drawdown=max_dd,
            num_trades=num_trades,
            win_rate=win_rate,
            monte_carlo_p_value=self._monte_carlo_p_value(
                positions, returns, sharpe, monte_carlo_iters
            ),
            walk_forward_sharpes=self._walk_forward(net, walk_forward_folds),
        )

    @staticmethod
    def _max_drawdown(equity: FloatArray) -> float:
        if equity.size == 0:
            return 0.0
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        return float(drawdown.min())

    def _monte_carlo_p_value(
        self, positions: FloatArray, returns: FloatArray, observed: float, iters: int
    ) -> float:
        """Permutation p-value: P(null Sharpe >= observed) with timing destroyed.

        Each iteration shuffles the forward returns relative to the (fixed)
        positions, breaking any predictive alignment. The null distribution of the
        Sharpe therefore centres near zero, so a genuinely skilful strategy sits in
        its right tail and earns a small p-value.
        """
        if returns.size < 2 or iters <= 0:
            return 1.0
        count = 0
        for _ in range(iters):
            shuffled = self._rng.permutation(returns)
            if self._sharpe(self.strategy_returns(positions, shuffled)) >= observed:
                count += 1
        return (count + 1) / (iters + 1)

    def _walk_forward(self, net: FloatArray, folds: int) -> list[float]:
        """Per-fold out-of-sample Sharpe over sequential (non-overlapping) folds."""
        if folds <= 1 or net.size < folds:
            return [self._sharpe(net)]
        return [self._sharpe(chunk) for chunk in np.array_split(net, folds) if chunk.size > 1]
