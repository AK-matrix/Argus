"""Tests for the ITCH 5.0 streaming parser.

A tiny well-formed ITCH stream is built in memory, gzipped, and fed through the
parser so the fixed-width binary decoding, ticker filtering via the locate map,
price scaling, and Order Replace decomposition are all exercised end to end
without needing the 13 GB file.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import pytest

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_ASK,
    SIDE_BID,
)
from argus.ingestion.itch_parser import ITCHParser, parse_itch_file

AAPL_LOCATE = 32
OTHER_LOCATE = 99
TS = 34_200_000_000_000  # 9:30am in ns from midnight.


def _frame(body: bytes) -> bytes:
    """Prepend the 2-byte big-endian length prefix used in the ITCH file format."""
    return struct.pack(">H", len(body)) + body


def _system_event() -> bytes:
    return _frame(b"S" + struct.pack(">HH", 0, 0) + TS.to_bytes(6, "big") + b"O")


def _stock_directory(locate: int, ticker: bytes) -> bytes:
    body = (
        b"R"
        + struct.pack(">HH", locate, 0)
        + TS.to_bytes(6, "big")
        + ticker.ljust(8)
        + b"\x00" * 20  # remaining R fields, unused by the parser.
    )
    return _frame(body)


def _add_order(locate: int, ref: int, side: bytes, shares: int, price: int) -> bytes:
    body = (
        b"A"
        + struct.pack(">HH", locate, 0)
        + TS.to_bytes(6, "big")
        + struct.pack(">Q", ref)
        + side
        + struct.pack(">I", shares)
        + b"AAPL    "
        + struct.pack(">I", price)
    )
    return _frame(body)


def _execute(locate: int, ref: int, shares: int) -> bytes:
    body = (
        b"E"
        + struct.pack(">HH", locate, 0)
        + TS.to_bytes(6, "big")
        + struct.pack(">Q", ref)
        + struct.pack(">I", shares)
        + struct.pack(">Q", 1)  # match number.
    )
    return _frame(body)


def _delete(locate: int, ref: int) -> bytes:
    body = b"D" + struct.pack(">HH", locate, 0) + TS.to_bytes(6, "big") + struct.pack(">Q", ref)
    return _frame(body)


def _replace(locate: int, orig: int, new: int, shares: int, price: int) -> bytes:
    body = (
        b"U"
        + struct.pack(">HH", locate, 0)
        + TS.to_bytes(6, "big")
        + struct.pack(">Q", orig)
        + struct.pack(">Q", new)
        + struct.pack(">I", shares)
        + struct.pack(">I", price)
    )
    return _frame(body)


def _write_stream(path: Path, messages: list[bytes]) -> None:
    with gzip.open(path, "wb") as handle:
        handle.write(b"".join(messages))


def test_parser_price_conversion_and_filtering(tmp_path: Path) -> None:
    """Only AAPL messages are emitted; price scales by 10000 to dollars."""
    path = tmp_path / "itch.gz"
    _write_stream(
        path,
        [
            _system_event(),
            _stock_directory(OTHER_LOCATE, b"MSFT"),
            _stock_directory(AAPL_LOCATE, b"AAPL"),
            _add_order(OTHER_LOCATE, 1, b"B", 100, 2_500_000),  # MSFT — filtered out.
            _add_order(AAPL_LOCATE, 2, b"S", 100, 1_100_000),  # AAPL ask @ $110.
        ],
    )
    messages = list(ITCHParser().stream_messages(path))
    assert len(messages) == 1
    msg = messages[0]
    assert msg.order_ref == 2
    assert msg.msg_type == MSG_NEW
    assert msg.side == SIDE_ASK
    assert msg.price == 1_100_000
    assert msg.price_dollars == pytest.approx(110.0)


def test_parser_add_execute_delete_sequence(tmp_path: Path) -> None:
    path = tmp_path / "itch.gz"
    _write_stream(
        path,
        [
            _stock_directory(AAPL_LOCATE, b"AAPL"),
            _add_order(AAPL_LOCATE, 10, b"B", 200, 1_099_900),
            _execute(AAPL_LOCATE, 10, 50),
            _delete(AAPL_LOCATE, 10),
        ],
    )
    messages = list(ITCHParser().stream_messages(path))
    assert [m.msg_type for m in messages] == [MSG_NEW, MSG_EXECUTE, MSG_CANCEL_FULL]
    assert messages[0].side == SIDE_BID
    # Execute/delete carry side and price inherited from the original add.
    assert all(m.side == SIDE_BID and m.price == 1_099_900 for m in messages)
    assert messages[1].shares == 50


def test_replace_decomposes_into_delete_and_add(tmp_path: Path) -> None:
    """An Order Replace becomes a full cancel of the old ref plus a new order."""
    path = tmp_path / "itch.gz"
    _write_stream(
        path,
        [
            _stock_directory(AAPL_LOCATE, b"AAPL"),
            _add_order(AAPL_LOCATE, 20, b"B", 300, 1_099_000),
            _replace(AAPL_LOCATE, 20, 21, 250, 1_098_000),
        ],
    )
    messages = list(ITCHParser().stream_messages(path))
    assert [m.msg_type for m in messages] == [MSG_NEW, MSG_CANCEL_FULL, MSG_NEW]
    cancel, add = messages[1], messages[2]
    assert cancel.order_ref == 20
    assert add.order_ref == 21
    assert add.shares == 250
    assert add.price == 1_098_000
    assert add.side == SIDE_BID  # side inherited from the replaced order.


def test_parse_itch_file_writes_csv(tmp_path: Path) -> None:
    path = tmp_path / "itch.gz"
    out = tmp_path / "AAPL_messages.csv"
    _write_stream(
        path,
        [
            _stock_directory(AAPL_LOCATE, b"AAPL"),
            _add_order(AAPL_LOCATE, 1, b"B", 100, 1_000_000),
            _add_order(AAPL_LOCATE, 2, b"S", 100, 1_001_000),
        ],
    )
    count = parse_itch_file(path, out)
    assert count == 2
    lines = out.read_text(encoding="ascii").strip().splitlines()
    assert lines[0] == "timestamp_ns,msg_type,order_ref,shares,price,side"
    assert len(lines) == 3


def test_max_messages_bound(tmp_path: Path) -> None:
    path = tmp_path / "itch.gz"
    _write_stream(
        path,
        [
            _stock_directory(AAPL_LOCATE, b"AAPL"),
            _add_order(AAPL_LOCATE, 1, b"B", 100, 1_000_000),
            _add_order(AAPL_LOCATE, 2, b"S", 100, 1_001_000),
            _add_order(AAPL_LOCATE, 3, b"B", 100, 999_000),
        ],
    )
    messages = list(ITCHParser().stream_messages(path, max_messages=2))
    assert len(messages) == 2
