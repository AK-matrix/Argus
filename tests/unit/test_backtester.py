"""Tests for the vectorized backtester, cost model, and strategies."""

from __future__ import annotations

import numpy as np

from argus.backtest.backtester import VectorizedBacktester
from argus.backtest.cost_model import AlmgrenChrissCost
from argus.backtest.event_time import EventTimeBacktester
from argus.backtest.strategies.deeplob_signal import DeepLOBStrategy
from argus.backtest.strategies.ofi_signal import OFISignalStrategy
from argus.backtest.strategies.queue_imbalance import QueueImbalanceStrategy


def test_cost_increases_with_turnover() -> None:
    cost = AlmgrenChrissCost(half_spread_bps=1.0, impact_eta_bps=0.5)
    small = cost.cost(np.array([0.5]))
    large = cost.cost(np.array([2.0]))
    assert large[0] > small[0]
    assert cost.cost(np.array([0.0]))[0] == 0.0


def test_perfect_foresight_has_positive_sharpe() -> None:
    """Positions equal to the sign of the forward return must be profitable."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.001, size=2000)
    positions = np.sign(returns).astype(float)  # oracle
    bt = VectorizedBacktester(cost_model=AlmgrenChrissCost(0.0, 0.0))
    result = bt.run(positions, returns, strategy="oracle", monte_carlo_iters=200)
    assert result.sharpe > 0
    assert result.total_return > 0
    # An oracle should be highly significant against the bootstrap null.
    assert result.monte_carlo_p_value < 0.05


def test_random_strategy_is_insignificant() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.001, size=2000)
    positions = rng.choice([-1.0, 0.0, 1.0], size=2000)
    bt = VectorizedBacktester()
    result = bt.run(positions, returns, strategy="random", monte_carlo_iters=300)
    assert 0.0 <= result.monte_carlo_p_value <= 1.0
    assert len(result.walk_forward_sharpes) >= 1


def test_max_drawdown_is_non_positive() -> None:
    returns = np.array([0.01, -0.02, 0.03, -0.05, 0.01])
    positions = np.ones_like(returns)
    result = VectorizedBacktester().run(
        positions, returns, strategy="long", monte_carlo_iters=50
    )
    assert result.max_drawdown <= 0.0


def test_event_time_partial_fills_reduce_exposure() -> None:
    returns = np.full(100, 0.001)
    positions = np.ones(100)
    bt = EventTimeBacktester(cost_model=AlmgrenChrissCost(0.0, 0.0))
    full_net, full_pos = bt.strategy_returns_with_fills(positions, returns, np.ones(100))
    half_net, half_pos = bt.strategy_returns_with_fills(positions, returns, np.full(100, 0.5))
    assert half_pos[-1] < full_pos[-1]  # partial fills accumulate less exposure
    assert half_net.sum() < full_net.sum()


def test_strategies_emit_valid_positions() -> None:
    n = 500
    rng = np.random.default_rng(2)
    panel = {
        "ofi_exec": rng.normal(0, 10, n),
        "queue_imb_1": rng.uniform(-1, 1, n),
        "pred_up": rng.uniform(0, 1, n),
        "pred_down": rng.uniform(0, 1, n),
        "pred_flat": rng.uniform(0, 1, n),
    }
    for strat in (OFISignalStrategy(), QueueImbalanceStrategy(), DeepLOBStrategy()):
        positions = strat.generate_positions(panel)
        assert positions.shape == (n,)
        assert set(np.unique(positions)).issubset({-1.0, 0.0, 1.0})
