"""FastAPI REST + WebSocket front-end.

Endpoints mirror the gRPC service over HTTP for browser/tooling access and add a
live WebSocket feature stream. State is resolved through the same
:class:`ArgusBackend`, so REST and gRPC never disagree.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from argus.api.backend import ArgusBackend
from argus.constants import DEFAULT_REDIS_URL, SNAPSHOT_LEVELS, TARGET_SYMBOL
from argus.logging import get_logger

log = get_logger(__name__)

_WS_INTERVAL_S = 0.2


def create_app(backend: ArgusBackend | None = None, redis_url: str = DEFAULT_REDIS_URL) -> FastAPI:
    """Build the FastAPI app, optionally with an injected backend (for tests)."""
    resolved_backend = backend if backend is not None else ArgusBackend(redis_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.backend = resolved_backend
        yield
        await resolved_backend.close()

    app = FastAPI(title="ARGUS API", version="2.0.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/lob/{symbol}")
    async def get_lob(symbol: str, levels: int = SNAPSHOT_LEVELS) -> dict[str, object]:
        lob = await resolved_backend.get_lob(symbol, levels)
        if lob is None:
            raise HTTPException(status_code=404, detail=f"no book state for {symbol}")
        return lob

    @app.get("/v1/features/{symbol}")
    async def get_features(symbol: str) -> dict[str, object]:
        feats = await resolved_backend.get_features(symbol)
        if feats is None:
            raise HTTPException(status_code=404, detail=f"no features for {symbol}")
        return feats

    @app.get("/v1/prediction/{symbol}")
    async def get_prediction(symbol: str) -> dict[str, object]:
        pred = await resolved_backend.get_prediction(symbol)
        if pred is None:
            raise HTTPException(status_code=404, detail=f"no prediction for {symbol}")
        return pred

    @app.get("/v1/backtest")
    async def get_backtest(strategy: str | None = None) -> list[dict[str, object]]:
        return resolved_backend.get_backtest(strategy)

    @app.websocket("/ws/features/{symbol}")
    async def stream_features(websocket: WebSocket, symbol: str = TARGET_SYMBOL) -> None:
        await websocket.accept()
        try:
            while True:
                feats = await resolved_backend.get_features(symbol)
                if feats is not None:
                    await websocket.send_json(feats)
                await asyncio.sleep(_WS_INTERVAL_S)
        except WebSocketDisconnect:
            log.info("ws_disconnect", symbol=symbol)

    return app
