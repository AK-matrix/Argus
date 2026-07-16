"""Ring buffer assembling the rolling 100-snapshot window for inference.

Maintains the last ``T`` depth vectors in a fixed-size circular array. ``push`` is
O(1); ``window`` returns the chronologically-ordered ``(T, 40)`` view once the
buffer has filled. Pre-allocating the array avoids per-event allocation on the
serving hot path.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from argus.constants import DEEPLOB_FEATURE_DIM, DEEPLOB_WINDOW

FloatArray = npt.NDArray[np.float32]


class LOBWindowBuffer:
    """Fixed-capacity circular buffer of depth vectors."""

    __slots__ = ("_window", "_dim", "_buffer", "_count", "_head")

    def __init__(self, window: int = DEEPLOB_WINDOW, dim: int = DEEPLOB_FEATURE_DIM) -> None:
        self._window = window
        self._dim = dim
        self._buffer = np.zeros((window, dim), dtype=np.float32)
        self._count = 0
        self._head = 0

    def push(self, depth: npt.NDArray[np.floating]) -> None:
        """Append one ``(40,)`` depth vector, overwriting the oldest when full."""
        self._buffer[self._head] = depth
        self._head = (self._head + 1) % self._window
        self._count = min(self._count + 1, self._window)

    @property
    def is_full(self) -> bool:
        return self._count >= self._window

    def window(self) -> FloatArray:
        """Return the ``(T, 40)`` window in chronological order.

        Raises if the buffer has not yet filled — callers gate on ``is_full``.
        """
        if not self.is_full:
            raise ValueError("window buffer is not full yet")
        # _head points at the oldest slot once full; roll to restore order.
        return np.roll(self._buffer, -self._head, axis=0).copy()
