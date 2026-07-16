"""Project-wide constants.

Every magic number the pipeline depends on lives here so that ITCH field
widths, price scaling, feature windows, and SLA thresholds are defined once and
referenced by name everywhere else.
"""

from __future__ import annotations

import os
from typing import Final

# --------------------------------------------------------------------------- #
# ITCH 5.0 binary wire format
# --------------------------------------------------------------------------- #
# Each message on the wire is framed by a 2-byte big-endian length prefix that
# counts the type byte plus the body. See the public Nasdaq TotalView-ITCH 5.0
# specification for field layouts.
ITCH_LENGTH_PREFIX_BYTES: Final[int] = 2
ITCH_PRICE_SCALE: Final[int] = 10_000  # 4-byte price integer is in $0.0001 units.
ITCH_TIMESTAMP_BYTES: Final[int] = 6  # nanoseconds since midnight, big-endian.
ITCH_STOCK_FIELD_BYTES: Final[int] = 8  # right-space-padded ticker, e.g. "AAPL    ".

# ITCH message type codes (single ASCII byte) that the parser cares about.
ITCH_SYSTEM_EVENT: Final[bytes] = b"S"
ITCH_STOCK_DIRECTORY: Final[bytes] = b"R"
ITCH_ADD_ORDER: Final[bytes] = b"A"
ITCH_ADD_ORDER_MPID: Final[bytes] = b"F"
ITCH_ORDER_EXECUTED: Final[bytes] = b"E"
ITCH_ORDER_EXECUTED_PRICE: Final[bytes] = b"C"
ITCH_ORDER_CANCEL: Final[bytes] = b"X"
ITCH_ORDER_DELETE: Final[bytes] = b"D"
ITCH_ORDER_REPLACE: Final[bytes] = b"U"
ITCH_TRADE: Final[bytes] = b"P"

# Total on-wire message length (including the type byte) per type code. Used to
# skip messages the pipeline ignores without decoding their bodies.
ITCH_MESSAGE_LENGTHS: Final[dict[bytes, int]] = {
    b"S": 12,
    b"R": 39,
    b"H": 25,
    b"Y": 20,
    b"L": 26,
    b"V": 35,
    b"W": 12,
    b"K": 28,
    b"J": 35,
    b"h": 21,
    b"A": 36,
    b"F": 40,
    b"E": 31,
    b"C": 36,
    b"X": 23,
    b"D": 19,
    b"U": 35,
    b"P": 44,
    b"Q": 40,
    b"B": 19,
    b"I": 50,
    b"N": 20,
    b"O": 48,
}

# --------------------------------------------------------------------------- #
# Pipeline message model (post-ITCH, LOBSTER-style event taxonomy)
# --------------------------------------------------------------------------- #
# The parser normalises ITCH events onto a compact 4-type scheme that the LOB
# engine and feature layer consume.
MSG_NEW: Final[int] = 1  # new resting limit order
MSG_CANCEL_PARTIAL: Final[int] = 2  # size reduction of a resting order
MSG_CANCEL_FULL: Final[int] = 3  # full removal of a resting order
MSG_EXECUTE: Final[int] = 4  # execution against a resting order

VALID_MSG_TYPES: Final[frozenset[int]] = frozenset(
    {MSG_NEW, MSG_CANCEL_PARTIAL, MSG_CANCEL_FULL, MSG_EXECUTE}
)

SIDE_BID: Final[int] = 1
SIDE_ASK: Final[int] = -1

TARGET_SYMBOL: Final[str] = "AAPL"

# Processed message CSV column order — the sole hand-off between ingestion and
# the rest of the pipeline.
MESSAGE_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp_ns",
    "msg_type",
    "order_ref",
    "shares",
    "price",
    "side",
)

# --------------------------------------------------------------------------- #
# LOB snapshot geometry
# --------------------------------------------------------------------------- #
SNAPSHOT_LEVELS: Final[int] = 20  # top-N levels materialised per snapshot.
DEEPLOB_LEVELS: Final[int] = 10  # levels fed to the model.
DEEPLOB_FEATURES_PER_LEVEL: Final[int] = 4  # bid_p, bid_v, ask_p, ask_v.
DEEPLOB_FEATURE_DIM: Final[int] = DEEPLOB_LEVELS * DEEPLOB_FEATURES_PER_LEVEL  # 40
DEEPLOB_WINDOW: Final[int] = 100  # T: snapshots per model input.

# --------------------------------------------------------------------------- #
# Feature computation
# --------------------------------------------------------------------------- #
OFI_LEVELS: Final[tuple[int, ...]] = (5, 10, 20)
QUEUE_IMBALANCE_LEVELS: Final[tuple[int, ...]] = (1, 5, 10)
VOLUME_IMBALANCE_LEVELS: Final[tuple[int, ...]] = (5, 10)

# Realized-volatility EWMA decay factors (RiskMetrics-style lambdas).
REALIZED_VOL_DECAYS: Final[tuple[float, ...]] = (0.94, 0.97, 0.99)

# Hawkes exponential-kernel decay (1/seconds) and baseline intensity.
HAWKES_BETA: Final[float] = 10.0
HAWKES_ALPHA: Final[float] = 0.5
HAWKES_MU: Final[float] = 1.0
HAWKES_REFIT_WINDOW: Final[int] = 1000  # events between background MLE refits.

# VWAP rolling windows in nanoseconds.
NS_PER_SECOND: Final[int] = 1_000_000_000
VWAP_WINDOWS_NS: Final[tuple[int, ...]] = (
    1 * NS_PER_SECOND,
    10 * NS_PER_SECOND,
    60 * NS_PER_SECOND,
)

BPS_SCALE: Final[float] = 10_000.0  # basis-points multiplier.

# --------------------------------------------------------------------------- #
# ML labelling
# --------------------------------------------------------------------------- #
LABEL_HORIZON_K: Final[int] = 5  # predict mid-price direction k snapshots ahead.
LABEL_FLAT_THRESHOLD: Final[float] = 0.0001  # |return| < 0.01% => flat.
LABEL_DOWN: Final[int] = 0
LABEL_FLAT: Final[int] = 1
LABEL_UP: Final[int] = 2
NUM_CLASSES: Final[int] = 3

# Chronological split fractions (no shuffling — avoids look-ahead leakage).
TRAIN_FRACTION: Final[float] = 0.60
VAL_FRACTION: Final[float] = 0.20
# Test fraction is the remainder (0.20).

# --------------------------------------------------------------------------- #
# Redis Streams
# --------------------------------------------------------------------------- #
STREAM_MAXLEN: Final[int] = 100_000
STREAM_TEMPLATES: Final[dict[str, str]] = {
    "lob": "argus:lob:{symbol}",
    "features": "argus:features:{symbol}",
    "bars_1ms": "argus:bars:{symbol}:1ms",
    "bars_100ms": "argus:bars:{symbol}:100ms",
    "bars_1s": "argus:bars:{symbol}:1s",
    "bars_1m": "argus:bars:{symbol}:1m",
    "predictions": "argus:predictions:{symbol}",
}
CONSUMER_GROUPS: Final[tuple[str, ...]] = ("pipeline", "storage", "api")

# --------------------------------------------------------------------------- #
# Resampler bar intervals (nanoseconds)
# --------------------------------------------------------------------------- #
BAR_INTERVALS_NS: Final[dict[str, int]] = {
    "1ms": 1_000_000,
    "10ms": 10_000_000,
    "100ms": 100_000_000,
    "1s": 1_000_000_000,
    "1m": 60_000_000_000,
}

# --------------------------------------------------------------------------- #
# Performance SLAs (nanoseconds) — asserted by pytest-benchmark.
# --------------------------------------------------------------------------- #
SLA_LOB_UPDATE_NS: Final[int] = 10_000  # 10 us P99
SLA_FEATURE_NS: Final[int] = 100_000  # 100 us P99
SLA_INFERENCE_NS: Final[int] = 500_000  # 500 us P99
SLA_REPLAY_THROUGHPUT_MSG_S: Final[int] = 500_000  # INSTANT-mode replay.

# --------------------------------------------------------------------------- #
# Infrastructure defaults (overridable via environment).
# --------------------------------------------------------------------------- #
# URLs default to localhost but are overridden by REDIS_URL / TIMESCALE_URL env
# vars, which docker-compose injects to point at the service containers.
DEFAULT_REDIS_URL: Final[str] = os.environ.get("REDIS_URL", "redis://localhost:6379")
DEFAULT_TIMESCALE_URL: Final[str] = os.environ.get(
    "TIMESCALE_URL", "postgresql://argus:argus@localhost:5432/argus"
)
DEFAULT_DATA_DIR: Final[str] = "data"
PROCESSED_MESSAGES_FILENAME: Final[str] = "AAPL_messages.csv"
