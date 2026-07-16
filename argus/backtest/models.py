"""Backtest result model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class BacktestResult:
    """Performance summary of a strategy run.

    ``monte_carlo_p_value`` is the fraction of bootstrap-null Sharpe ratios that
    match or exceed the realised Sharpe — a low value means the result is
    unlikely under the null of no timing skill.
    """

    strategy: str
    total_return: float
    sharpe: float
    sharpe_annualized: float
    sortino: float
    calmar: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    monte_carlo_p_value: float
    walk_forward_sharpes: list[float] = field(default_factory=list)

    def to_mapping(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "total_return": self.total_return,
            "sharpe": self.sharpe,
            "sharpe_annualized": self.sharpe_annualized,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "num_trades": self.num_trades,
            "win_rate": self.win_rate,
            "monte_carlo_p_value": self.monte_carlo_p_value,
            "walk_forward_sharpes": self.walk_forward_sharpes,
        }
