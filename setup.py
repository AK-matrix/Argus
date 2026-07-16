"""Cython extension build for the LOB hot path.

The pure-Python :class:`argus.lob.lob_python.LimitOrderBook` is the reference
implementation and always available. This builds an optional compiled accelerator
(``argus.lob.lob_engine``); when a C compiler or Cython is absent the build is
skipped and the runtime transparently falls back to pure Python (see
``argus/lob/__init__.py``). Build in place with ``make build-ext``.
"""

from __future__ import annotations

from setuptools import Extension, setup

try:
    import numpy as np
    from Cython.Build import cythonize

    extensions = cythonize(
        [
            Extension(
                "argus.lob.lob_engine",
                ["argus/lob/lob_engine.pyx"],
                include_dirs=[np.get_include()],
            )
        ],
        compiler_directives={"language_level": "3", "boundscheck": False, "wraparound": False},
    )
except ImportError:  # Cython/numpy unavailable — ship pure Python only.
    extensions = []

setup(ext_modules=extensions)
