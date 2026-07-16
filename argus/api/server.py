"""Runs the gRPC and FastAPI servers together in one process.

``python -m argus.api.server`` starts the async gRPC server and a uvicorn-hosted
FastAPI app concurrently, sharing the event loop. This backs the ``argus-api``
container.
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn

from argus.api.grpc.server import serve as serve_grpc
from argus.api.rest.app import create_app
from argus.constants import DEFAULT_REDIS_URL
from argus.logging import get_logger

log = get_logger(__name__)


async def _run(http_port: int, grpc_port: int, redis_url: str) -> None:
    app = create_app(redis_url=redis_url)
    config = uvicorn.Config(app, host="0.0.0.0", port=http_port, log_level="info")  # noqa: S104
    server = uvicorn.Server(config)
    log.info("api_server_starting", http_port=http_port, grpc_port=grpc_port)
    await asyncio.gather(serve_grpc(grpc_port, redis_url), server.serve())


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the ARGUS gRPC + REST API server.")
    ap.add_argument("--port", type=int, default=8000, help="FastAPI HTTP port.")
    ap.add_argument("--grpc-port", type=int, default=50051)
    ap.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    args = ap.parse_args()
    asyncio.run(_run(args.port, args.grpc_port, args.redis_url))


if __name__ == "__main__":
    main()
