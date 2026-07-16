"""Create the Redis Streams consumer groups the pipeline relies on.

Idempotent: run once after Redis starts (or any time). Each stream/group pair is
created with ``MKSTREAM`` so groups can be declared before any data is produced.
"""

from __future__ import annotations

import argparse
import asyncio

from argus.constants import CONSUMER_GROUPS, DEFAULT_REDIS_URL, STREAM_TEMPLATES
from argus.logging import get_logger
from argus.streaming.consumer import RedisStreamConsumer

log = get_logger(__name__)


async def setup(redis_url: str, symbols: list[str]) -> None:
    consumer = RedisStreamConsumer(redis_url)
    try:
        for symbol in symbols:
            for template in STREAM_TEMPLATES.values():
                stream = template.format(symbol=symbol)
                for group in CONSUMER_GROUPS:
                    await consumer.ensure_group(stream, group)
        log.info("redis_streams_ready", symbols=symbols, groups=CONSUMER_GROUPS)
    finally:
        await consumer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Provision Redis Streams consumer groups.")
    ap.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    ap.add_argument("--symbols", default="AAPL", help="Comma-separated symbols.")
    args = ap.parse_args()
    asyncio.run(setup(args.redis_url, args.symbols.split(",")))


if __name__ == "__main__":
    main()
