"""Export a trained DeepLOB to ONNX and validate parity with PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from argus.constants import DEEPLOB_FEATURE_DIM, DEEPLOB_WINDOW
from argus.logging import get_logger

log = get_logger(__name__)


def export_and_validate(model: nn.Module, onnx_path: str | Path, device: torch.device) -> float:
    """Export ``model`` to ONNX and return the max abs probability difference.

    Validates that (a) ONNX Runtime reproduces PyTorch within tolerance and
    (b) the output probabilities sum to 1. Raises if either check fails.
    """
    model.eval()
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.randn(1, 1, DEEPLOB_WINDOW, DEEPLOB_FEATURE_DIM, device=device)

    # dynamo=False selects the TorchScript exporter, which handles the LSTM
    # cleanly and avoids the onnxscript dependency of the newer dynamo path.
    torch.onnx.export(
        model,
        (sample,),
        str(onnx_path),
        input_names=["lob_window"],
        output_names=["probabilities"],
        dynamic_axes={"lob_window": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    with torch.no_grad():
        torch_out = model(sample).cpu().numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"lob_window": sample.cpu().numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - onnx_out)))
    prob_sum = float(onnx_out.sum(axis=1)[0])
    if max_abs_diff > 1e-4:
        raise ValueError(f"ONNX/PyTorch divergence too large: {max_abs_diff}")
    if abs(prob_sum - 1.0) > 1e-5:
        raise ValueError(f"probabilities do not sum to 1: {prob_sum}")

    log.info("onnx_validated", path=str(onnx_path), max_abs_diff=max_abs_diff, prob_sum=prob_sum)
    return max_abs_diff


def _load_state_and_export() -> None:  # pragma: no cover - CLI convenience
    """Re-export from a saved ``deeplob.pt`` without retraining."""
    import argparse

    from argus.ml.training.deeplob import DeepLOB

    ap = argparse.ArgumentParser(description="Export a saved DeepLOB checkpoint to ONNX.")
    ap.add_argument("--checkpoint", default="argus/ml/models/deeplob.pt")
    ap.add_argument("--onnx", default="argus/ml/models/deeplob.onnx")
    args = ap.parse_args()

    device = torch.device("cpu")
    model = DeepLOB().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    export_and_validate(model, args.onnx, device)


if __name__ == "__main__":
    _load_state_and_export()
