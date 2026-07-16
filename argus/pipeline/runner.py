"""Pipeline runner: message -> LOB -> features -> streams -> storage.

Two modes:

* ``--no-io`` — pure in-process replay (LOB + features, optional inference). Used
  by ``make replay`` and the throughput benchmark; no Redis or database needed.
* full — additionally publishes features to Redis Streams, caches the latest
  state for the API, and bulk-inserts messages into TimescaleDB. Backs the
  ``argus-pipeline`` container.

Every hot-path stage is timed into a Prometheus histogram; the cheap LOB
invariants run after every message and the full structural audit runs
periodically.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING

from argus.constants import (
    DEFAULT_REDIS_URL,
    DEFAULT_TIMESCALE_URL,
    STREAM_TEMPLATES,
    TARGET_SYMBOL,
)
from argus.features.engine import FeatureComputationEngine, _depth_matrix
from argus.features.models import FeatureTick
from argus.ingestion.models import OrderMessage
from argus.ingestion.replay_engine import ReplayEngine, ReplayMode, ReplaySpec
from argus.lob.lob_python import LimitOrderBook
from argus.lob.models import LOBSnapshot
from argus.lob.validator import InvariantViolationError, validate_cheap, validate_full
from argus.logging import get_logger
from argus.ml.window_buffer import LOBWindowBuffer
from argus.observability import metrics

if TYPE_CHECKING:
    from argus.api.backend import ArgusBackend
    from argus.ml.predictor import ONNXPredictor
    from argus.storage.redis_store import RedisFeatureStore
    from argus.storage.timescale import TimescaleDBWriter
    from argus.streaming.producer import RedisStreamProducer

log = get_logger(__name__)

_FULL_AUDIT_EVERY = 50_000
_DB_BATCH = 10_000


class PipelineRunner:
    """Drives one or more symbols through the full analytics pipeline."""

    def __init__(
        self,
        symbols: list[str],
        *,
        no_io: bool = False,
        redis_url: str = DEFAULT_REDIS_URL,
        timescale_url: str = DEFAULT_TIMESCALE_URL,
        model_dir: str | Path = "argus/ml/models",
        enable_metrics: bool = True,
        infer: bool = True,
    ) -> None:
        self._symbols = symbols
        self._no_io = no_io
        self._redis_url = redis_url
        self._timescale_url = timescale_url
        self._model_dir = Path(model_dir)
        self._enable_metrics = enable_metrics
        self._infer = infer
        self._lobs = {s: LimitOrderBook(strict=False) for s in symbols}
        self._engines = {s: FeatureComputationEngine(s) for s in symbols}
        self._buffers = {s: LOBWindowBuffer() for s in symbols}
        self._prev_ts = {s: 0 for s in symbols}
        self._audit_counter = 0
        self._last_tick: FeatureTick | None = None
        self._last_snapshot: LOBSnapshot | None = None
        # IO handles, populated by _init_io in full mode.
        self._producer: RedisStreamProducer | None = None
        self._store: RedisFeatureStore | None = None
        self._writer: TimescaleDBWriter | None = None
        self._backend: ArgusBackend | None = None
        self._predictor: ONNXPredictor | None = None

    async def run(
        self, specs: list[ReplaySpec], mode: ReplayMode, max_messages: int | None = None
    ) -> int:
        """Replay ``specs`` through the pipeline; returns messages processed."""
        await self._init_io()
        msg_batch: list[OrderMessage] = []
        processed = 0
        start = time.perf_counter()
        try:
            engine = ReplayEngine(mode)
            async for msg in engine.replay(specs):
                self._process(msg)
                processed += 1
                if not self._no_io:
                    msg_batch.append(msg)
                    await self._publish(msg)
                    if len(msg_batch) >= _DB_BATCH and self._writer is not None:
                        await self._writer.write_messages(msg_batch)
                        msg_batch.clear()
                if max_messages is not None and processed >= max_messages:
                    break
            if self._writer is not None and msg_batch:
                await self._writer.write_messages(msg_batch)
        finally:
            await self._close_io()

        elapsed = time.perf_counter() - start
        log.info(
            "pipeline_complete",
            processed=processed,
            seconds=round(elapsed, 3),
            throughput_msg_s=round(processed / elapsed, 0) if elapsed else 0,
        )
        return processed

    def _process(self, msg: OrderMessage) -> None:
        symbol = msg.symbol
        lob = self._lobs[symbol]

        t0 = time.perf_counter()
        lob.apply(msg)
        if self._enable_metrics:
            metrics.LOB_UPDATE_LATENCY.observe(time.perf_counter() - t0)

        try:
            validate_cheap(lob, self._prev_ts[symbol])
        except InvariantViolationError as exc:
            if self._enable_metrics:
                metrics.INVARIANT_VIOLATIONS.labels(symbol=symbol).inc()
            log.error("invariant_violation", symbol=symbol, error=str(exc))
        self._prev_ts[symbol] = lob.last_timestamp_ns

        self._audit_counter += 1
        if self._audit_counter % _FULL_AUDIT_EVERY == 0 and lob.order_map:
            validate_full(lob)

        t1 = time.perf_counter()
        snapshot = lob.get_top_n()
        tick = self._engines[symbol].update(msg, snapshot)
        if self._enable_metrics:
            metrics.FEATURE_LATENCY.observe(time.perf_counter() - t1)
            metrics.MESSAGES_PROCESSED.labels(symbol=symbol).inc()
            metrics.FEATURES_EMITTED.labels(symbol=symbol).inc()

        buffer = self._buffers[symbol]
        buffer.push(_depth_matrix(snapshot).reshape(-1))
        if self._predictor is not None and buffer.is_full:
            t2 = time.perf_counter()
            tick.pred_up, tick.pred_flat, tick.pred_down = self._predictor.predict(buffer.window())
            if self._enable_metrics:
                metrics.INFERENCE_LATENCY.observe(time.perf_counter() - t2)
                metrics.PREDICTIONS_EMITTED.labels(symbol=symbol).inc()

        self._last_tick = tick
        self._last_snapshot = snapshot

    async def _init_io(self) -> None:
        self._predictor = self._load_predictor()
        if self._no_io:
            return

        from argus.api.backend import ArgusBackend
        from argus.storage.redis_store import RedisFeatureStore
        from argus.storage.timescale import TimescaleDBWriter
        from argus.streaming.producer import RedisStreamProducer

        self._producer = RedisStreamProducer(self._redis_url)
        self._store = RedisFeatureStore(self._redis_url)
        self._backend = ArgusBackend(store=self._store)
        self._writer = TimescaleDBWriter(self._timescale_url)
        await self._writer.connect()
        await self._writer.ensure_schema()
        if self._enable_metrics:
            metrics.start_metrics_server()

    def _load_predictor(self) -> ONNXPredictor | None:
        if not self._infer:
            return None
        onnx = self._model_dir / "deeplob.onnx"
        norm = self._model_dir / "normalizer.npz"
        if not (onnx.exists() and norm.exists()):
            log.info("predictor_disabled", reason="model artifacts absent")
            return None
        from argus.ml.predictor import ONNXPredictor

        log.info("predictor_loaded", model=str(onnx))
        return ONNXPredictor(onnx, norm)

    async def _publish(self, msg: OrderMessage) -> None:
        if self._producer is None or self._backend is None or self._last_tick is None:
            return
        t0 = time.perf_counter()
        await self._producer.publish(
            STREAM_TEMPLATES["features"].format(symbol=msg.symbol), self._last_tick.to_mapping()
        )
        if self._enable_metrics:
            metrics.REDIS_PUBLISH_LATENCY.observe(time.perf_counter() - t0)
        if self._last_snapshot is not None:
            await self._backend.publish_state(self._last_tick, self._last_snapshot)

    async def _close_io(self) -> None:
        for res in (self._producer, self._store, self._writer, self._backend):
            close = getattr(res, "close", None)
            if close is not None:
                result = close()
                if asyncio.iscoroutine(result):
                    await result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the ARGUS pipeline over a message CSV.")
    ap.add_argument("--messages", default="data/processed/AAPL_messages.csv")
    ap.add_argument("--symbols", default=TARGET_SYMBOL)
    ap.add_argument("--replay-speed", default="INSTANT", choices=[m.value for m in ReplayMode])
    ap.add_argument("--no-io", action="store_true", help="In-process only (no Redis/DB).")
    ap.add_argument("--no-infer", action="store_true", help="Skip ONNX inference.")
    ap.add_argument("--max-messages", type=int, default=None)
    ap.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    ap.add_argument("--timescale-url", default=DEFAULT_TIMESCALE_URL)
    args = ap.parse_args()

    symbols = args.symbols.split(",")
    specs = [ReplaySpec(args.messages, symbols[0])]
    runner = PipelineRunner(
        symbols,
        no_io=args.no_io,
        redis_url=args.redis_url,
        timescale_url=args.timescale_url,
        enable_metrics=not args.no_io,
        infer=not args.no_infer,
    )
    asyncio.run(runner.run(specs, ReplayMode(args.replay_speed), args.max_messages))


if __name__ == "__main__":
    main()
