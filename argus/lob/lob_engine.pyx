# cython: language_level=3, boundscheck=False, wraparound=False
"""Cython hot path for LOB reconstruction.

A compiled mirror of :class:`argus.lob.lob_python.LimitOrderBook`. The price-level
maps stay as Python ``SortedDict`` objects at the boundary (their C-accelerated
tree already dominates level insert/delete), while the per-message dispatch, the
``order_map`` lookups, and the doubly-linked-list splicing run as typed C code
with bounds checking disabled — removing the interpreter overhead that caps the
pure-Python engine near ~10^5 msg/s and targeting the >500K msg/s SLA.

The public surface matches the pure-Python engine exactly so the two are
interchangeable; ``argus/lob/__init__.py`` prefers this module when it has been
compiled. Build with ``python setup.py build_ext --inplace``.
"""

import numpy as np
cimport numpy as cnp
from sortedcontainers import SortedDict

from argus.constants import (
    MSG_CANCEL_FULL,
    MSG_CANCEL_PARTIAL,
    MSG_EXECUTE,
    MSG_NEW,
    SIDE_BID,
    SNAPSHOT_LEVELS,
    ITCH_PRICE_SCALE,
)
from argus.lob.models import LOBSnapshot


cdef class _Node:
    """Doubly-linked-list node holding one order."""
    cdef public long long order_id
    cdef public long long size
    cdef public long long timestamp_ns
    cdef public _Node prev
    cdef public _Node next

    def __cinit__(self, long long order_id, long long size, long long timestamp_ns):
        self.order_id = order_id
        self.size = size
        self.timestamp_ns = timestamp_ns
        self.prev = None
        self.next = None


cdef class _Level:
    """One price level: FIFO list of orders plus cached aggregates."""
    cdef public long long price
    cdef public long long total_size
    cdef public long long order_count
    cdef public _Node head
    cdef public _Node tail

    def __cinit__(self, long long price):
        self.price = price
        self.total_size = 0
        self.order_count = 0
        self.head = None
        self.tail = None

    cdef _Node append(self, long long order_id, long long size, long long ts):
        cdef _Node node = _Node(order_id, size, ts)
        if self.tail is None:
            self.head = self.tail = node
        else:
            node.prev = self.tail
            self.tail.next = node
            self.tail = node
        self.total_size += size
        self.order_count += 1
        return node

    cdef void remove(self, _Node node):
        cdef _Node prev = node.prev
        cdef _Node nxt = node.next
        if prev is None:
            self.head = nxt
        else:
            prev.next = nxt
        if nxt is None:
            self.tail = prev
        else:
            nxt.prev = prev
        self.total_size -= node.size
        self.order_count -= 1


cdef class CythonLOBEngine:
    """Compiled price-time priority book with the pure-Python public surface."""

    cdef object bid_levels          # SortedDict[int, _Level]
    cdef object ask_levels          # SortedDict[int, _Level]
    cdef dict order_map             # order_id -> (side, price, _Node)
    cdef public long long last_timestamp_ns

    def __cinit__(self):
        self.bid_levels = SortedDict()
        self.ask_levels = SortedDict()
        self.order_map = {}
        self.last_timestamp_ns = 0

    cdef object _levels(self, int side):
        return self.bid_levels if side == SIDE_BID else self.ask_levels

    cpdef void apply(self, object msg):
        cdef int mtype = msg.msg_type
        if mtype == MSG_NEW:
            self._add(msg)
        elif mtype == MSG_CANCEL_PARTIAL or mtype == MSG_EXECUTE:
            self._reduce(msg, msg.shares)
        elif mtype == MSG_CANCEL_FULL:
            self._remove(msg)
        self.last_timestamp_ns = msg.timestamp_ns

    cdef void _add(self, object msg):
        cdef object levels = self._levels(msg.side)
        cdef long long price = msg.price
        cdef _Level level = levels.get(price)
        if level is None:
            level = _Level(price)
            levels[price] = level
        cdef _Node node = level.append(msg.order_ref, msg.shares, msg.timestamp_ns)
        self.order_map[msg.order_ref] = (msg.side, price, node)

    cdef void _reduce(self, object msg, long long shares):
        cdef object ref = self.order_map.get(msg.order_ref)
        if ref is None:
            return
        cdef int side = ref[0]
        cdef long long price = ref[1]
        cdef _Node node = ref[2]
        cdef object level = self._levels(side)[price]
        if node.size - shares > 0:
            node.size -= shares
            level.total_size -= shares
        else:
            self._detach(side, price, node)

    cdef void _remove(self, object msg):
        cdef object ref = self.order_map.get(msg.order_ref)
        if ref is None:
            return
        self._detach(ref[0], ref[1], ref[2])

    cdef void _detach(self, int side, long long price, _Node node):
        cdef object levels = self._levels(side)
        cdef _Level level = levels[price]
        level.remove(node)
        if level.order_count == 0:
            del levels[price]
        del self.order_map[node.order_id]

    cpdef object best_bid(self):
        if len(self.bid_levels) == 0:
            return None
        return self.bid_levels.keys()[-1]

    cpdef object best_ask(self):
        if len(self.ask_levels) == 0:
            return None
        return self.ask_levels.keys()[0]

    cpdef object get_top_n(self, int n=SNAPSHOT_LEVELS):
        bids = self._side_array(self.bid_levels, n, True)
        asks = self._side_array(self.ask_levels, n, False)
        return LOBSnapshot(timestamp_ns=self.last_timestamp_ns, bids=bids, asks=asks)

    cdef object _side_array(self, object levels, int n, bint reverse):
        cdef int total = len(levels)
        cdef int count = n if n < total else total
        if count == 0:
            return np.empty((0, 4), dtype=np.float64)
        cdef cnp.ndarray[cnp.float64_t, ndim=2] out = np.empty((count, 4), dtype=np.float64)
        keys = levels.keys()
        cdef int row, idx
        cdef _Level level
        for row in range(count):
            idx = total - 1 - row if reverse else row
            level = levels[keys[idx]]
            out[row, 0] = level.price / <double>ITCH_PRICE_SCALE
            out[row, 1] = level.total_size
            out[row, 2] = level.order_count
            out[row, 3] = row
        return out

    def __len__(self):
        return len(self.order_map)
