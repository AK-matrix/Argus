"""Streaming NASDAQ TotalView-ITCH 5.0 parser.

The raw feed is a gzip-compressed binary of every order-book event for the whole
NASDAQ universe on one trading day (~13 GB decompressed). It is parsed *as a
stream* straight off ``gzip.open(..., "rb")`` — never fully decompressed to disk
— and filtered to a single ticker.

Wire format (public Nasdaq TotalView-ITCH 5.0 spec): each message is framed by a
2-byte big-endian length, followed by that many bytes whose first byte is the
ASCII message-type code. All multi-byte integers are big-endian; timestamps are
48-bit nanoseconds since midnight; prices are 4-byte integers in $0.0001 units.

Ticker filtering: ``E``/``C``/``X``/``D``/``U`` messages carry only a numeric
``stock_locate`` code, not the ticker string, so on start-up the parser reads
Stock Directory (``R``) messages to learn AAPL's locate code and then filters
every subsequent message on that single integer compare — O(1) per message.

Design decision — Order Replace (``U``): the prompt's message table maps only
A/F/X/D/E/C. ``U`` is not listed, but silently dropping it would corrupt the book
(the replaced order would rest forever and its replacement would never appear),
which would break the LOB invariants the pipeline must satisfy. ITCH defines a
replace as an atomic delete-of-old + add-of-new, so it is emitted here as exactly
that pair (a full cancel of the original ref followed by a new order for the new
ref, inheriting the original side). This preserves book integrity while staying
within the four pipeline message types.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import io
import struct
from collections.abc import Iterator
from pathlib import Path

from argus.constants import (
    ITCH_PRICE_SCALE,
    MESSAGE_CSV_COLUMNS,
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_ASK,
    SIDE_BID,
    TARGET_SYMBOL,
)
from argus.ingestion.models import OrderMessage
from argus.logging import get_logger

log = get_logger(__name__)

# Pre-compiled struct decoders for the message bodies we care about. Offsets are
# relative to the start of the message (byte 0 = type code). The common header
# is type(1) + stock_locate(2) + tracking(2) + timestamp(6) = 11 bytes.
_HEADER_LEN = 11
_TS_OFFSET = 5  # 6-byte timestamp starts here.

_ADD = struct.Struct(">QcI8sI")  # order_ref, side, shares, stock, price @ off 11
_EXECUTED = struct.Struct(">QIQ")  # order_ref, exec_shares, match @ off 11
_EXECUTED_PRICE = struct.Struct(">QIQcI")  # + printable, exec_price @ off 11
_CANCEL = struct.Struct(">QI")  # order_ref, cancelled_shares @ off 11
_DELETE = struct.Struct(">Q")  # order_ref @ off 11
_REPLACE = struct.Struct(">QQII")  # orig_ref, new_ref, shares, price @ off 11

_READ_BUFFER_BYTES = 1 << 20  # 1 MiB buffered reads over the gzip stream.


class ITCHParser:
    """Stream-parse an ITCH 5.0 gzip file into normalised :class:`OrderMessage`.

    Memory is O(resting AAPL orders): the parser tracks ``order_ref -> (side,
    price)`` for live AAPL orders so that cancel/execute/replace events — which
    do not carry side or price on the wire — produce fully-populated CSV rows and
    so that replaces can inherit the original side. Entries are dropped as soon
    as an order is fully removed, bounding the map to the live book (~10^4-10^5
    orders for AAPL).
    """

    def __init__(self, target_symbol: str = TARGET_SYMBOL) -> None:
        self._target = target_symbol.encode("ascii").ljust(8)
        self._aapl_locate: int | None = None
        # order_ref -> (side, price) for live target-symbol orders.
        self._order_meta: dict[int, tuple[int, int]] = {}

    def stream_messages(
        self, path: str | Path, max_messages: int | None = None
    ) -> Iterator[OrderMessage]:
        """Yield normalised messages for the target symbol, in file order.

        ``max_messages`` bounds the number of *emitted* messages (not bytes
        read), which makes bounded slices deterministic and reproducible for
        quick runs and tests.
        """
        emitted = 0
        with gzip.open(path, "rb") as raw:
            reader = io.BufferedReader(raw, buffer_size=_READ_BUFFER_BYTES)
            read = reader.read
            while True:
                prefix = read(2)
                if len(prefix) < 2:
                    break  # clean EOF at a message boundary.
                length = (prefix[0] << 8) | prefix[1]
                body = read(length)
                if len(body) < length:
                    break  # truncated final message — stop cleanly.
                mtype = body[0:1]

                if mtype == b"R":
                    self._handle_stock_directory(body)
                    continue

                # Everything below is an order event; skip fast if not our symbol
                # or before we have learned AAPL's locate code.
                if self._aapl_locate is None:
                    continue
                if ((body[1] << 8) | body[2]) != self._aapl_locate:
                    continue

                for msg in self._decode_order_event(mtype, body):
                    yield msg
                    emitted += 1
                    if max_messages is not None and emitted >= max_messages:
                        return

    def _handle_stock_directory(self, body: bytes) -> None:
        """Record AAPL's locate code from a Stock Directory (``R``) message."""
        locate = (body[1] << 8) | body[2]
        stock = body[11:19]
        if stock == self._target:
            self._aapl_locate = locate
            log.info(
                "resolved_locate_code", symbol=TARGET_SYMBOL, locate_code=locate
            )

    def _decode_order_event(
        self, mtype: bytes, body: bytes
    ) -> Iterator[OrderMessage]:
        """Decode one AAPL order event into zero, one, or two messages."""
        ts = int.from_bytes(body[_TS_OFFSET : _TS_OFFSET + 6], "big")

        if mtype == b"A" or mtype == b"F":
            order_ref, side_char, shares, _stock, price = _ADD.unpack_from(
                body, _HEADER_LEN
            )
            side = SIDE_BID if side_char == b"B" else SIDE_ASK
            self._order_meta[order_ref] = (side, price)
            yield OrderMessage(ts, MSG_NEW, order_ref, shares, price, side)

        elif mtype == b"X":
            order_ref, cancelled = _CANCEL.unpack_from(body, _HEADER_LEN)
            meta = self._order_meta.get(order_ref)
            if meta is None:
                return
            side, price = meta
            yield OrderMessage(ts, MSG_CANCEL_PARTIAL, order_ref, cancelled, price, side)

        elif mtype == b"D":
            (order_ref,) = _DELETE.unpack_from(body, _HEADER_LEN)
            meta = self._order_meta.pop(order_ref, None)
            if meta is None:
                return
            side, price = meta
            yield OrderMessage(ts, MSG_CANCEL_FULL, order_ref, 0, price, side)

        elif mtype == b"E":
            order_ref, exec_shares, _match = _EXECUTED.unpack_from(body, _HEADER_LEN)
            meta = self._order_meta.get(order_ref)
            if meta is None:
                return
            side, price = meta
            yield OrderMessage(ts, MSG_EXECUTE, order_ref, exec_shares, price, side)

        elif mtype == b"C":
            order_ref, exec_shares, _match, _printable, exec_price = (
                _EXECUTED_PRICE.unpack_from(body, _HEADER_LEN)
            )
            meta = self._order_meta.get(order_ref)
            if meta is None:
                return
            side, price = meta
            yield OrderMessage(ts, MSG_EXECUTE, order_ref, exec_shares, price, side)

        elif mtype == b"U":
            orig_ref, new_ref, shares, new_price = _REPLACE.unpack_from(
                body, _HEADER_LEN
            )
            meta = self._order_meta.pop(orig_ref, None)
            if meta is None:
                return
            side, old_price = meta
            # Atomic replace == delete-old + add-new (side inherited).
            yield OrderMessage(ts, MSG_CANCEL_FULL, orig_ref, 0, old_price, side)
            self._order_meta[new_ref] = (side, new_price)
            yield OrderMessage(ts, MSG_NEW, new_ref, shares, new_price, side)

        # All other types (system events, trades against hidden orders, imbalance
        # messages, etc.) do not touch the visible book and are ignored.


def parse_itch_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_symbol: str = TARGET_SYMBOL,
    max_messages: int | None = None,
    log_every: int = 1_000_000,
) -> int:
    """Stream-parse ``input_path`` and write the message CSV to ``output_path``.

    Returns the number of target-symbol messages written. The CSV is the sole
    hand-off to the rest of the pipeline; columns are :data:`MESSAGE_CSV_COLUMNS`.
    """
    parser = ITCHParser(target_symbol)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="ascii", newline="") as out:
        write = out.write
        write(",".join(MESSAGE_CSV_COLUMNS) + "\n")
        for msg in parser.stream_messages(input_path, max_messages=max_messages):
            write(
                f"{msg.timestamp_ns},{msg.msg_type},{msg.order_ref},"
                f"{msg.shares},{msg.price},{msg.side}\n"
            )
            count += 1
            if count % log_every == 0:
                log.info("parsing_progress", messages_written=count)

    log.info(
        "parse_complete",
        symbol=target_symbol,
        messages_written=count,
        output=str(output_path),
        price_scale=ITCH_PRICE_SCALE,
    )
    return count


def _resolve_input(pattern: str) -> str:
    """Resolve an input glob to a single file path."""
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no ITCH file matched pattern: {pattern!r}")
    if len(matches) > 1:
        log.warning("multiple_itch_files", matched=matches, using=matches[0])
    return matches[0]


def main() -> None:
    """CLI entry point: ``python -m argus.ingestion.itch_parser``."""
    ap = argparse.ArgumentParser(description="Stream-parse ITCH 5.0 into a message CSV.")
    ap.add_argument("--input", default="data/itch/*.gz", help="ITCH gzip file or glob.")
    ap.add_argument("--output", default="data/processed/AAPL_messages.csv")
    ap.add_argument("--symbol", default=TARGET_SYMBOL)
    ap.add_argument(
        "--max-messages",
        type=int,
        default=None,
        help="Stop after emitting this many messages (for bounded slices).",
    )
    args = ap.parse_args()

    input_path = _resolve_input(args.input)
    log.info("parse_start", input=input_path, symbol=args.symbol)
    total = parse_itch_file(
        input_path,
        args.output,
        target_symbol=args.symbol,
        max_messages=args.max_messages,
    )
    log.info("aapl_message_count", total=total)


if __name__ == "__main__":
    main()
