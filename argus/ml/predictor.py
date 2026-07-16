"""ONNX Runtime inference engine for DeepLOB.

Targets sub-500 µs P99 by pre-allocating the input buffer once and reusing it,
running single-thread CPU sessions (no cross-op thread hand-off overhead for a
batch of 1), and applying the training normalization in-place. Input is a
``(100, 40)`` raw depth window; output is the ``(P_down, P_flat, P_up)`` triple.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from argus.constants import (
    DEEPLOB_FEATURE_DIM,
    DEEPLOB_WINDOW,
    LABEL_DOWN,
    LABEL_FLAT,
    LABEL_UP,
)
from argus.logging import get_logger
from argus.ml.training.dataset import Normalizer

log = get_logger(__name__)


class ONNXPredictor:
    """Low-latency DeepLOB predictor over ONNX Runtime."""

    def __init__(
        self, onnx_path: str | Path, normalizer_path: str | Path, intra_op_threads: int = 4
    ) -> None:
        options = ort.SessionOptions()
        # A small thread pool parallelises the convolution ops (the bulk of the
        # FLOPs) for a batch of 1; more threads add contention without benefit.
        options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._normalizer = Normalizer.load(normalizer_path)
        self._mean = self._normalizer.mean.astype(np.float32)
        self._std = self._normalizer.std.astype(np.float32)
        # Pre-allocated hot-path buffer: (batch=1, channel=1, T, F).
        self._buffer = np.zeros((1, 1, DEEPLOB_WINDOW, DEEPLOB_FEATURE_DIM), dtype=np.float32)

    def predict(self, window: npt.NDArray[np.floating]) -> tuple[float, float, float]:
        """Return ``(pred_up, pred_flat, pred_down)`` for a ``(100, 40)`` window."""
        np.subtract(window, self._mean, out=self._buffer[0, 0])
        self._buffer[0, 0] /= self._std
        probs = self._session.run(None, {self._input_name: self._buffer})[0][0]
        return (
            float(probs[LABEL_UP]),
            float(probs[LABEL_FLAT]),
            float(probs[LABEL_DOWN]),
        )

    def predict_raw(self, window: npt.NDArray[np.floating]) -> npt.NDArray[np.float32]:
        """Return the raw ``(P_down, P_flat, P_up)`` probability vector."""
        np.subtract(window, self._mean, out=self._buffer[0, 0])
        self._buffer[0, 0] /= self._std
        outputs = self._session.run(None, {self._input_name: self._buffer})
        result: npt.NDArray[np.float32] = outputs[0][0]
        return result
