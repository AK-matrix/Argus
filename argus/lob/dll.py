"""Intrusive doubly-linked list with O(1) removal by node handle.

Each price level keeps its resting orders in FIFO (price-time) priority. New
orders append to the tail; cancellations and executions must remove an *exact*
order from the middle of the queue in O(1). That requires holding a direct
reference to the node (stored in the book's ``order_map``), which a plain Python
list cannot provide — hence this small intrusive list.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class DLLNode(Generic[T]):
    """A list node. ``prev``/``next`` are ``None`` at the ends."""

    __slots__ = ("value", "prev", "next")

    def __init__(self, value: T) -> None:
        self.value: T = value
        self.prev: DLLNode[T] | None = None
        self.next: DLLNode[T] | None = None


class DoublyLinkedList(Generic[T]):
    """FIFO doubly-linked list. ``append`` is O(1); ``remove`` is O(1)."""

    __slots__ = ("head", "tail", "_size")

    def __init__(self) -> None:
        self.head: DLLNode[T] | None = None
        self.tail: DLLNode[T] | None = None
        self._size = 0

    def append(self, value: T) -> DLLNode[T]:
        """Append ``value`` at the tail and return its node handle."""
        node: DLLNode[T] = DLLNode(value)
        if self.tail is None:
            self.head = self.tail = node
        else:
            node.prev = self.tail
            self.tail.next = node
            self.tail = node
        self._size += 1
        return node

    def remove(self, node: DLLNode[T]) -> None:
        """Unlink ``node`` in O(1). The caller guarantees it belongs to this list."""
        prev, nxt = node.prev, node.next
        if prev is None:
            self.head = nxt
        else:
            prev.next = nxt
        if nxt is None:
            self.tail = prev
        else:
            nxt.prev = prev
        # Detach so a double-remove cannot corrupt the list.
        node.prev = node.next = None
        self._size -= 1

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        node = self.head
        while node is not None:
            yield node.value
            node = node.next
