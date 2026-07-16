"""Backtest runner: replay a held-out slice, run strategies, write results.

Builds a feature panel by replaying messages through the LOB and feature engine,
computes forward mid-price returns, runs each built-in strategy through the
vectorized backtester, and writes the Sharpe / Monte-Carlo p-value report to
``backtest_results.json``. The slice is taken from later in the session
(``--skip``) so it does not overlap the training window — a genuine held-out
evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from argus.backtest.backtester import VectorizedBacktester
from argus.backtest.strategies.base import Panel, Strategy
from argus.backtest.strategies.microprice_reversion import MicroPriceReversionStrategy
from argus.backtest.strategies.ofi_signal import OFISignalStrategy
from argus.backtest.strategies.queue_imbalance import QueueImbalanceStrategy
from argus.features.engine import FeatureComputationEngine
from argus.ingestion.replay_engine import read_messages_csv
from argus.lob.lob_python import LimitOrderBook
from argus.logging import get_logger

log = get_logger(__name__)
FloatArray = npt.NDArray[np.float64]


def build_panel(
    message_csv: str | Path, *, skip: int = 0, max_events: int | None = None
) -> tuple[Panel, FloatArray]:
    """Replay a slice and return ``(feature_panel, forward_returns)``."""
    lob = LimitOrderBook(strict=False)
    engine = FeatureComputationEngine()
    mids: list[float] = []
    ofi_exec: list[float] = []
    queue_imb_1: list[float] = []
    micro: list[float] = []
    vwap_10s: list[float] = []
    seen = 0
    kept = 0
    for msg in read_messages_csv(message_csv):
        # During warmup only advance the book (cheap); feature state is started
        # fresh at the slice boundary — the transient is negligible over 10^5 events.
        if seen < skip:
            lob.apply(msg)
            seen += 1
            continue
        seen += 1
        tick = engine.update(msg, lob.apply_message(msg))
        mids.append(tick.mid_price)
        ofi_exec.append(tick.ofi_exec)
        queue_imb_1.append(tick.queue_imb_1)
        micro.append(tick.micro_price)
        vwap_10s.append(tick.vwap_10s)
        kept += 1
        if max_events is not None and kept >= max_events:
            break

    mid = np.asarray(mids, dtype=np.float64)
    forward_returns = np.zeros_like(mid)
    if mid.size > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            forward_returns[:-1] = np.where(mid[:-1] > 0, np.diff(mid) / mid[:-1], 0.0)
    panel: Panel = {
        "mid_price": mid,
        "ofi_exec": np.asarray(ofi_exec),
        "queue_imb_1": np.asarray(queue_imb_1),
        "micro_price": np.asarray(micro),
        "vwap_10s": np.asarray(vwap_10s),
    }
    log.info("panel_built", events=kept)
    return panel, forward_returns


def run_strategies(
    panel: Panel, returns: FloatArray, strategies: list[Strategy]
) -> list[dict[str, object]]:
    """Backtest each strategy and return their result mappings."""
    backtester = VectorizedBacktester()
    results: list[dict[str, object]] = []
    for strat in strategies:
        positions = strat.generate_positions(panel)
        result = backtester.run(positions, returns, strategy=strat.name)
        results.append(result.to_mapping())
        log.info(
            "backtest_done",
            strategy=strat.name,
            sharpe=round(result.sharpe, 4),
            p_value=round(result.monte_carlo_p_value, 4),
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run built-in strategies on a held-out slice.")
    ap.add_argument("--messages", default="data/processed/AAPL_messages.csv")
    ap.add_argument("--skip", type=int, default=1_600_000, help="Held-out offset (post-training).")
    ap.add_argument("--max-events", type=int, default=150_000)
    ap.add_argument("--results", default="backtest_results.json")
    args = ap.parse_args()

    panel, returns = build_panel(args.messages, skip=args.skip, max_events=args.max_events)
    strategies: list[Strategy] = [
        OFISignalStrategy(),
        QueueImbalanceStrategy(),
        MicroPriceReversionStrategy(),
    ]
    results = run_strategies(panel, returns, strategies)
    Path(args.results).write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("backtest_results_written", path=args.results, strategies=len(results))


if __name__ == "__main__":
    main()
