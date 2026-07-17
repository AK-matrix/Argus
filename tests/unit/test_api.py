"""API tests: REST endpoints and gRPC RPCs against a seeded backend.

State is seeded through a fakeredis-backed store, so both front-ends are
exercised end to end without a live Redis or a running pipeline.

The REST app is driven through ``httpx.ASGITransport`` rather than starlette's
``TestClient``: TestClient's required http backend changed between starlette
versions (httpx -> httpx2), whereas ASGITransport is httpx's own stable API and
talks to the ASGI app directly.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import fakeredis.aioredis
import grpc
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from argus.api.backend import ArgusBackend
from argus.api.grpc.generated import argus_pb2, argus_pb2_grpc
from argus.api.grpc.server import ArgusServicer
from argus.api.rest.app import create_app
from argus.constants import MSG_NEW, SIDE_ASK, SIDE_BID
from argus.features.engine import FeatureComputationEngine
from argus.ingestion.models import OrderMessage
from argus.lob.lob_python import LimitOrderBook
from argus.storage.redis_store import RedisFeatureStore


async def _seed_backend(tmp_path: Path) -> ArgusBackend:
    """Build a backend with one published tick/snapshot and a backtest file."""
    store = RedisFeatureStore(client=fakeredis.aioredis.FakeRedis())
    results = tmp_path / "backtest_results.json"
    results.write_text(
        json.dumps(
            [{"strategy": "ofi_signal", "sharpe": 1.23, "monte_carlo_p_value": 0.02,
              "max_drawdown": -0.05}]
        ),
        encoding="utf-8",
    )
    backend = ArgusBackend(store=store, backtest_results=results)

    lob = LimitOrderBook()
    engine = FeatureComputationEngine()
    for oid, (side, price) in enumerate(
        [(SIDE_BID, 1_000_000), (SIDE_BID, 999_900), (SIDE_ASK, 1_000_100), (SIDE_ASK, 1_000_200)],
        start=1,
    ):
        msg = OrderMessage(oid, MSG_NEW, oid, 100, price, side)
        snapshot = lob.apply_message(msg)
        tick = engine.update(msg, snapshot)
    tick.pred_up, tick.pred_flat, tick.pred_down = 0.5, 0.3, 0.2
    await backend.publish_state(tick, snapshot)
    return backend


@pytest.fixture
async def backend(tmp_path: Path) -> ArgusBackend:
    return await _seed_backend(tmp_path)


@asynccontextmanager
async def _client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    """An httpx client wired straight to the ASGI app (no network, no TestClient)."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://argus.test"
    ) as client:
        yield client


async def test_rest_lob_returns_levels(backend: ArgusBackend) -> None:
    async with _client(create_app(backend=backend)) as client:
        resp = await client.get("/v1/lob/AAPL?levels=20")
        assert resp.status_code == 200
        body = resp.json()
        assert body["symbol"] == "AAPL"
        assert len(body["bids"]) >= 1 and len(body["asks"]) >= 1
        assert body["bids"][0]["price"] < body["asks"][0]["price"]


async def test_rest_features_and_prediction(backend: ArgusBackend) -> None:
    async with _client(create_app(backend=backend)) as client:
        feats = (await client.get("/v1/features/AAPL")).json()
        assert feats["symbol"] == "AAPL"
        assert "mid_price" in feats

        pred = (await client.get("/v1/prediction/AAPL")).json()
        assert abs(pred["pred_up"] + pred["pred_flat"] + pred["pred_down"] - 1.0) < 1e-6


async def test_rest_backtest_and_health(backend: ArgusBackend) -> None:
    async with _client(create_app(backend=backend)) as client:
        assert (await client.get("/health")).json() == {"status": "ok"}
        bt = (await client.get("/v1/backtest")).json()
        assert bt[0]["strategy"] == "ofi_signal"


async def test_rest_missing_symbol_is_404(backend: ArgusBackend) -> None:
    async with _client(create_app(backend=backend)) as client:
        assert (await client.get("/v1/features/TSLA")).status_code == 404


async def test_grpc_get_prediction_and_lob(backend: ArgusBackend) -> None:
    server = grpc.aio.server()
    argus_pb2_grpc.add_ArgusServiceServicer_to_server(ArgusServicer(backend), server)
    port = server.add_insecure_port("[::]:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
            stub = argus_pb2_grpc.ArgusServiceStub(channel)

            health = await stub.HealthCheck(argus_pb2.HealthRequest())
            assert health.status == "SERVING"

            pred = await stub.GetPrediction(argus_pb2.PredictionRequest(symbol="AAPL"))
            total = pred.pred_up + pred.pred_flat + pred.pred_down
            assert abs(total - 1.0) < 1e-6

            lob = await stub.GetLOB(argus_pb2.LOBRequest(symbol="AAPL", levels=20))
            assert len(lob.bids) >= 1
            assert lob.bids[0].price < lob.asks[0].price
    finally:
        await server.stop(grace=None)
