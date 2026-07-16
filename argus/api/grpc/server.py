"""Async gRPC server exposing the ARGUS service.

Thin translation layer: each RPC resolves state through :class:`ArgusBackend`
(Redis-backed) and maps it onto the generated protobuf messages. Missing state
returns a well-formed zero-valued response rather than an error, so a client
always gets a valid message.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import grpc

from argus.api.backend import ArgusBackend
from argus.api.grpc.generated import argus_pb2, argus_pb2_grpc
from argus.constants import DEFAULT_REDIS_URL
from argus.logging import get_logger

log = get_logger(__name__)

_STREAM_INTERVAL_S = 0.1


def _levels(rows: object) -> list[argus_pb2.Level]:
    out: list[argus_pb2.Level] = []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                out.append(
                    argus_pb2.Level(
                        price=float(row.get("price", 0.0)),
                        size=float(row.get("size", 0.0)),
                        order_count=float(row.get("order_count", 0.0)),
                    )
                )
    return out


class ArgusServicer(argus_pb2_grpc.ArgusServiceServicer):  # type: ignore[misc]
    """Implements the ArgusService RPCs over an :class:`ArgusBackend`."""

    def __init__(self, backend: ArgusBackend) -> None:
        self._backend = backend

    async def GetLOB(
        self, request: argus_pb2.LOBRequest, context: grpc.aio.ServicerContext
    ) -> argus_pb2.LOBResponse:
        levels = request.levels or 20
        lob = await self._backend.get_lob(request.symbol, levels)
        if lob is None:
            return argus_pb2.LOBResponse(symbol=request.symbol)
        return argus_pb2.LOBResponse(
            symbol=request.symbol,
            timestamp_ns=int(lob.get("timestamp_ns", 0)),
            bids=_levels(lob.get("bids")),
            asks=_levels(lob.get("asks")),
        )

    async def GetFeatures(
        self, request: argus_pb2.FeaturesRequest, context: grpc.aio.ServicerContext
    ) -> argus_pb2.FeaturesResponse:
        feats = await self._backend.get_features(request.symbol)
        if feats is None:
            return argus_pb2.FeaturesResponse(symbol=request.symbol)
        return argus_pb2.FeaturesResponse(
            symbol=request.symbol,
            timestamp_ns=int(feats.get("timestamp_ns", 0)),
            mid_price=float(feats.get("mid_price", 0.0)),
            micro_price=float(feats.get("micro_price", 0.0)),
            spread_bps=float(feats.get("spread_bps", 0.0)),
            ofi_10=float(feats.get("ofi_10", 0.0)),
            queue_imb_1=float(feats.get("queue_imb_1", 0.0)),
            hawkes_intensity=float(feats.get("hawkes_intensity", 0.0)),
        )

    async def GetPrediction(
        self, request: argus_pb2.PredictionRequest, context: grpc.aio.ServicerContext
    ) -> argus_pb2.PredictionResponse:
        return await self._prediction(request.symbol)

    async def StreamPredictions(
        self, request: argus_pb2.PredictionRequest, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[argus_pb2.PredictionResponse]:
        while True:
            if context.cancelled():
                return
            yield await self._prediction(request.symbol)
            await asyncio.sleep(_STREAM_INTERVAL_S)

    async def GetBacktest(
        self, request: argus_pb2.BacktestRequest, context: grpc.aio.ServicerContext
    ) -> argus_pb2.BacktestResponse:
        results = self._backend.get_backtest(request.strategy or None)
        if not results:
            return argus_pb2.BacktestResponse(strategy=request.strategy)
        r = results[0]
        return argus_pb2.BacktestResponse(
            strategy=str(r.get("strategy", request.strategy)),
            sharpe=float(r.get("sharpe", 0.0)),
            monte_carlo_p_value=float(r.get("monte_carlo_p_value", 1.0)),
            max_drawdown=float(r.get("max_drawdown", 0.0)),
        )

    async def HealthCheck(
        self, request: argus_pb2.HealthRequest, context: grpc.aio.ServicerContext
    ) -> argus_pb2.HealthResponse:
        return argus_pb2.HealthResponse(status="SERVING")

    async def _prediction(self, symbol: str) -> argus_pb2.PredictionResponse:
        pred = await self._backend.get_prediction(symbol)
        if pred is None:
            return argus_pb2.PredictionResponse(symbol=symbol)
        return argus_pb2.PredictionResponse(
            symbol=symbol,
            timestamp_ns=int(pred.get("timestamp_ns", 0)),
            pred_up=float(pred.get("pred_up", 0.0)),
            pred_flat=float(pred.get("pred_flat", 0.0)),
            pred_down=float(pred.get("pred_down", 0.0)),
        )


async def serve(port: int = 50051, redis_url: str = DEFAULT_REDIS_URL) -> None:
    """Start the async gRPC server and block until terminated."""
    server = grpc.aio.server()
    backend = ArgusBackend(redis_url)
    argus_pb2_grpc.add_ArgusServiceServicer_to_server(ArgusServicer(backend), server)
    server.add_insecure_port(f"[::]:{port}")
    await server.start()
    log.info("grpc_server_started", port=port)
    await server.wait_for_termination()
