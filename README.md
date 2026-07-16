# ARGUS — LOB Reconstruction & Microstructure Analytics Engine

ARGUS ingests raw **NASDAQ TotalView-ITCH 5.0** binary data, reconstructs the
full limit order book (LOB) at individual-order resolution using a price-time
priority queue, computes microstructural signals (OFI, micro-price, Hawkes
intensity, queue imbalance, realized volatility, VWAP), streams features through
Redis Streams, persists ticks in TimescaleDB, serves DeepLOB predictions over
ONNX Runtime, and exposes everything through gRPC and FastAPI.

The engine reconstructs a **true price-time priority book** — a sorted map of
price levels, each a FIFO doubly-linked list of individual orders, plus a
hash map from order id to its list node for O(1) cancellation. This is the
material difference from aggregated (Binance-style) feeds: ITCH gives every
order an identity, so a cancel removes an exact order from its exact queue
position rather than decrementing a level total.

## Architecture

```
  [ NASDAQ ITCH 5.0 binary .gz ]  (13 GB, streamed — never fully decompressed)
              |
              |  itch_parser: 2-byte length frame -> type byte -> fixed fields
              |  Stock Directory (R) builds locate_code -> ticker; filter AAPL
              v
  data/processed/AAPL_messages.csv   (timestamp_ns, msg_type, order_ref, shares, price, side)
              |
              |  ReplayEngine (INSTANT / REALTIME / ACCELERATED)
              v
  [ LOB RECONSTRUCTION ]  price-time priority queue
     bid_levels: SortedDict[price -> PriceLevel]   (descending)
     ask_levels: SortedDict[price -> PriceLevel]   (ascending)
     order_map:  dict[order_id -> OrderRef]         (O(1) cancel/execute)
     PriceLevel: DLL of Orders in FIFO priority
     7 invariants checked after every message
              |
              |  LOBSnapshot (numpy, top-20 levels)
              v
  [ FEATURES ]  vectorized NumPy
     OFI (5/10/20) + decomposed (new/cancel/exec) | micro-price | spread_bps
     Hawkes intensity (recursive O(1)) | realized vol (EWMA x3) | VWAP (1s/10s/60s)
     queue imbalance (order-count, ITCH-exclusive) | volume imbalance
              |
      +-------+------------------------------+
      v                                      v
  [ RESAMPLER ]                        [ ML INFERENCE ]
  time/volume/dollar/event bars        ONNX DeepLOB, (100,40) -> P(up/flat/down)
      |                                      |
      +------------------+-------------------+
                         v
  [ REDIS STREAMS ]  argus:lob:* / argus:features:* / argus:bars:* / argus:predictions:*
  consumer groups: pipeline, storage, api  (XADD / XREADGROUP / XACK)
                         |
        +----------------+----------------+
        v                v                v
  [ TIMESCALEDB ]   [ REDIS CACHE ]  [ BACKTEST ]
  hypertables       hot features    vectorized, Almgren-Chriss,
  COPY bulk insert                  walk-forward, Monte Carlo p-value
                         |
                         v
  [ API ]  gRPC (GetLOB/GetFeatures/GetPrediction/StreamPredictions)
           FastAPI (/v1/lob, /v1/features, /v1/prediction, /v1/backtest) + WebSocket
  [ OBSERVABILITY ]  Prometheus + Grafana + OpenTelemetry, structlog JSON

  Deployment: Docker Compose (timescaledb, redis, argus-pipeline, argus-api, grafana)
```

## Data setup

The raw feed is a NASDAQ ITCH 5.0 binary, gzip-compressed, placed at
`data/itch/*.gz`. It is **stream-parsed directly** — never fully decompressed to
disk. The parser reads Stock Directory (`R`) messages to build the
`locate_code -> ticker` map, then filters every subsequent message to AAPL.

```bash
make parse-itch          # data/itch/*.gz -> data/processed/AAPL_messages.csv
# or bound the run for a quick slice:
python -m argus.ingestion.itch_parser --input 'data/itch/*.gz' \
    --output data/processed/AAPL_messages.csv --max-messages 5000000
```

`AAPL_messages.csv` is the sole input to the rest of the pipeline.

## Running locally

```bash
pip install -e .[dev]
make parse-itch          # produce AAPL_messages.csv
make replay              # replay through the LOB in INSTANT mode (in-process)
make up                  # bring up the 5-service Docker stack
```

Grafana is at http://localhost:3000 (anonymous access enabled), the REST API at
http://localhost:8000, and gRPC at `localhost:50051`.

## Tests

```bash
make test                # unit suite (LOB invariants, features, parser, ...)
make test-all            # + integration (testcontainers) + benchmarks
make lint                # ruff + mypy --strict
```

Correctness of the LOB is enforced by Hypothesis property-based tests that
replay arbitrary valid message sequences and assert all 7 book invariants.

## Performance targets

| Component                       | Target        |
|---------------------------------|---------------|
| LOB update (message apply)      | < 10 µs P99   |
| Feature computation             | < 100 µs P99  |
| ONNX inference                  | < 500 µs P99  |
| Replay throughput (INSTANT)     | > 500K msg/s  |
| End-to-end (message→prediction) | < 5 ms P99    |

Measured numbers for this machine are recorded in `benchmarks/` after
`make test-all`.

## Notes on the build environment

- The Cython hot path (`argus/lob/lob_engine.pyx`) is optional. When a C
  compiler and the compiled extension are present it is used automatically;
  otherwise the engine transparently falls back to the pure-Python
  implementation, which is the reference for correctness. Build with
  `make build-ext`.
- `deeplob.onnx` is tracked with git-lfs.
