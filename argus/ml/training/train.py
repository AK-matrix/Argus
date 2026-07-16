"""DeepLOB training loop.

Chronological splits, leakage-free normalization (both in :mod:`dataset`), a
class-weighted cross-entropy to counter the heavy "flat" majority, per-epoch
checkpoints, and a final test report (accuracy + per-class F1) written to
``training_results.json``. Minibatches are shuffled within the *training* split
only — the train/val/test boundaries stay chronological, so no future data leaks
into fitting.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader

from argus.constants import NUM_CLASSES
from argus.logging import get_logger
from argus.ml.training.dataset import DatasetSplits, build_splits
from argus.ml.training.deeplob import DeepLOB

log = get_logger(__name__)

_CLASS_NAMES = ("down", "flat", "up")
IntArray = npt.NDArray[np.int64]


def _class_weights(dataset: DataLoader[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """Inverse-frequency class weights from the training labels."""
    counts = Counter[int]()
    for _, targets in dataset:
        counts.update(int(t) for t in targets)
    total = sum(counts.values())
    weights = torch.ones(NUM_CLASSES)
    for cls in range(NUM_CLASSES):
        if counts.get(cls, 0):
            weights[cls] = total / (NUM_CLASSES * counts[cls])
    return weights


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, IntArray]:
    """Return ``(mean_loss, accuracy, confusion_matrix)`` over a loader."""
    model.eval()
    total_loss = 0.0
    n = 0
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            probs = model(x)
            total_loss += float(loss_fn(torch.log(probs + 1e-12), y)) * x.size(0)
            preds = probs.argmax(dim=1)
            for t, p in zip(y.cpu().numpy(), preds.cpu().numpy(), strict=True):
                confusion[t, p] += 1
            n += x.size(0)
    accuracy = float(np.trace(confusion) / max(confusion.sum(), 1))
    return total_loss / max(n, 1), accuracy, confusion


def _per_class_f1(confusion: IntArray) -> dict[str, float]:
    """Per-class F1 from a confusion matrix (rows = true, cols = predicted)."""
    f1: dict[str, float] = {}
    for cls in range(NUM_CLASSES):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        denom = precision + recall
        f1[_CLASS_NAMES[cls]] = float(2 * precision * recall / denom) if denom else 0.0
    return f1


def train(
    splits: DatasetSplits,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[DeepLOB, dict[str, object]]:
    """Train DeepLOB and return the best model plus a metrics report."""
    train_loader = DataLoader(splits.train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(splits.val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(splits.test, batch_size=batch_size, shuffle=False)

    model = DeepLOB().to(device)
    # NLLLoss over log-probabilities == class-weighted cross-entropy on the
    # softmax the model already emits.
    loss_fn = nn.NLLLoss(weight=_class_weights(train_loader).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            probs = model(x)
            loss = loss_fn(torch.log(probs + 1e-12), y)
            loss.backward()
            optimizer.step()
            running += float(loss) * x.size(0)
            seen += x.size(0)
        train_loss = running / max(seen, 1)
        val_loss, val_acc, _ = _evaluate(model, val_loader, loss_fn, device)
        log.info(
            "epoch", epoch=epoch, train_loss=round(train_loss, 5),
            val_loss=round(val_loss, 5), val_accuracy=round(val_acc, 5),
        )
        print(
            f"epoch {epoch:2d} | train_loss {train_loss:.5f} | "
            f"val_loss {val_loss:.5f} | val_acc {val_acc:.4f}"
        )
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc}
        )
        torch.save(model.state_dict(), checkpoint_dir / f"deeplob_epoch{epoch:02d}.pt")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    test_loss, test_acc, confusion = _evaluate(model, test_loader, loss_fn, device)
    f1 = _per_class_f1(confusion)
    print(f"\nTEST accuracy {test_acc:.4f} | per-class F1 {f1}")

    report: dict[str, object] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "best_val_loss": best_val,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "f1_per_class": f1,
        "confusion_matrix": confusion.tolist(),
        "history": history,
        "train_samples": len(splits.train),
        "val_samples": len(splits.val),
        "test_samples": len(splits.test),
    }
    return model, report


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DeepLOB on reconstructed AAPL snapshots.")
    ap.add_argument("--messages", default="data/processed/AAPL_messages.csv")
    ap.add_argument("--max-snapshots", type=int, default=300_000)
    ap.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Advance past this many messages before recording (skips pre-market).",
    )
    ap.add_argument(
        "--horizon",
        type=int,
        default=100,
        help="Label horizon in snapshots (PRD nominal 5 is degenerate at event resolution).",
    )
    ap.add_argument(
        "--flat-threshold",
        type=float,
        default=2e-5,
        help="Flat-class return threshold, calibrated to balance classes.",
    )
    ap.add_argument("--cache", default=None, help="npz cache for the snapshot matrix.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--out-dir", default="argus/ml/models")
    ap.add_argument("--results", default="training_results.json")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("training_start", device=str(device), max_snapshots=args.max_snapshots)

    splits = build_splits(
        args.messages,
        max_snapshots=args.max_snapshots,
        skip=args.skip,
        horizon=args.horizon,
        flat_threshold=args.flat_threshold,
        cache_path=args.cache,
    )
    report_label_config = {"horizon": args.horizon, "flat_threshold": args.flat_threshold}
    model, report = train(
        splits,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=Path(args.checkpoint_dir),
        device=device,
    )
    report.update(report_label_config)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "deeplob.pt")
    splits.normalizer.save(out_dir / "normalizer.npz")

    from argus.ml.training.export_onnx import export_and_validate

    onnx_path = out_dir / "deeplob.onnx"
    max_abs_diff = export_and_validate(model, onnx_path, device)
    report["onnx_max_abs_diff"] = max_abs_diff

    Path(args.results).write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("training_complete", results=args.results, onnx=str(onnx_path))


if __name__ == "__main__":
    main()
