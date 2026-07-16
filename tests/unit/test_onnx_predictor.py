"""Tests for ONNX export, the low-latency predictor, and the window buffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from argus.constants import DEEPLOB_FEATURE_DIM, DEEPLOB_WINDOW
from argus.ml.predictor import ONNXPredictor
from argus.ml.training.dataset import Normalizer
from argus.ml.training.deeplob import DeepLOB
from argus.ml.training.export_onnx import export_and_validate
from argus.ml.window_buffer import LOBWindowBuffer


@pytest.fixture(scope="module")
def predictor(tmp_path_factory: pytest.TempPathFactory) -> ONNXPredictor:
    tmp = tmp_path_factory.mktemp("model")
    onnx_path = tmp / "deeplob.onnx"
    norm_path = tmp / "normalizer.npz"
    torch.manual_seed(0)
    export_and_validate(DeepLOB(), onnx_path, torch.device("cpu"))
    Normalizer(
        mean=np.zeros(DEEPLOB_FEATURE_DIM), std=np.ones(DEEPLOB_FEATURE_DIM)
    ).save(norm_path)
    return ONNXPredictor(onnx_path, norm_path)


def _window() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.normal(size=(DEEPLOB_WINDOW, DEEPLOB_FEATURE_DIM)).astype(np.float32)


def test_export_matches_pytorch(tmp_path: Path) -> None:
    diff = export_and_validate(DeepLOB(), tmp_path / "m.onnx", torch.device("cpu"))
    assert diff <= 1e-4


def test_prediction_is_probability_triplet(predictor: ONNXPredictor) -> None:
    up, flat, down = predictor.predict(_window())
    assert all(0.0 <= p <= 1.0 for p in (up, flat, down))
    assert abs((up + flat + down) - 1.0) < 1e-5  # sums to 1 within tolerance


def test_prediction_shape(predictor: ONNXPredictor) -> None:
    raw = predictor.predict_raw(_window())
    assert raw.shape == (3,)


def test_window_buffer_fills_and_orders() -> None:
    buf = LOBWindowBuffer(window=DEEPLOB_WINDOW, dim=DEEPLOB_FEATURE_DIM)
    assert not buf.is_full
    for i in range(DEEPLOB_WINDOW):
        buf.push(np.full(DEEPLOB_FEATURE_DIM, float(i), dtype=np.float32))
    assert buf.is_full
    window = buf.window()
    assert window.shape == (DEEPLOB_WINDOW, DEEPLOB_FEATURE_DIM)
    # Oldest first, newest last.
    assert window[0, 0] == 0.0
    assert window[-1, 0] == float(DEEPLOB_WINDOW - 1)


def test_window_buffer_evicts_oldest() -> None:
    buf = LOBWindowBuffer(window=3, dim=2)
    for i in range(5):  # 0,1,2,3,4 -> keeps 2,3,4
        buf.push(np.full(2, float(i), dtype=np.float32))
    window = buf.window()
    assert list(window[:, 0]) == [2.0, 3.0, 4.0]


def test_window_buffer_raises_before_full() -> None:
    buf = LOBWindowBuffer(window=5, dim=2)
    buf.push(np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError, match="not full"):
        buf.window()
