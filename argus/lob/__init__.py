"""LOB engine package.

Exposes :func:`create_lob`, which returns the compiled Cython engine when it has
been built (``make build-ext``) and otherwise the pure-Python reference engine.
Both expose the same surface (``apply``/``get_top_n``/``best_bid``/``best_ask``),
so callers are agnostic to which is active.
"""

from __future__ import annotations

from argus.lob.lob_python import LimitOrderBook

try:
    from argus.lob.lob_engine import CythonLOBEngine

    _CYTHON_AVAILABLE = True
except ImportError:
    CythonLOBEngine = None  # type: ignore[assignment,misc]
    _CYTHON_AVAILABLE = False


def cython_available() -> bool:
    """True when the compiled hot path is importable."""
    return _CYTHON_AVAILABLE


def create_lob(strict: bool = False, prefer_cython: bool = True) -> LimitOrderBook:
    """Return an order-book engine, preferring the compiled one when present.

    The Cython engine has no ``strict`` mode (it is used only on well-formed
    replay data), so a request for ``strict=True`` always uses pure Python.
    """
    if prefer_cython and _CYTHON_AVAILABLE and not strict:
        return CythonLOBEngine()  # type: ignore[return-value]
    return LimitOrderBook(strict=strict)


__all__ = ["LimitOrderBook", "create_lob", "cython_available"]
