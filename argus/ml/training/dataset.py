"""DeepLOB dataset construction from the reconstructed order book.

The raw model input is the sequence of top-10 depth snapshots produced by
replaying the message stream through the LOB. For each event we record the 40-dim
vector ``[bid_p, bid_v, ask_p, ask_v] x 10 levels`` and the mid-price. Windows of
``T=100`` consecutive snapshots form the inputs; the label is the mid-price
direction ``k=5`` snapshots ahead (flat if ``|return| < 0.01%``).

Splits are strictly chronological (60/20/20, no shuffling) and normalization
statistics are computed on the *training* window only — both essential to avoid
look-ahead leakage. The fitted mean/std are persisted so the serving predictor
applies the identical transform.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

from argus.constants import (
    DEEPLOB_FEATURE_DIM,
    DEEPLOB_WINDOW,
    LABEL_DOWN,
    LABEL_FLAT,
    LABEL_FLAT_THRESHOLD,
    LABEL_HORIZON_K,
    LABEL_UP,
    TRAIN_FRACTION,
    VAL_FRACTION,
)
from argus.features.engine import _depth_matrix
from argus.ingestion.replay_engine import read_messages_csv
from argus.lob.lob_python import LimitOrderBook
from argus.logging import get_logger

log = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


def build_snapshot_matrix(
    message_csv: str | Path,
    max_snapshots: int | None = None,
    skip: int = 0,
    cache_path: str | Path | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Replay messages and return ``(snapshots (M,40), mids (M,))``.

    One row per applied message. O(M) memory in the number of snapshots kept.
    ``skip`` advances the book past the first ``skip`` messages *before* recording
    begins (the book stays consistent), which is used to train on the
    active regular-hours window rather than the thin pre-market open. When
    ``cache_path`` exists the matrix is loaded from it, skipping the replay.
    """
    if cache_path is not None and Path(cache_path).exists():
        cached = np.load(cache_path)
        log.info("snapshot_matrix_cache_hit", path=str(cache_path), rows=cached["snaps"].shape[0])
        return cached["snaps"], cached["mids"]

    lob = LimitOrderBook(strict=False)
    snaps: list[FloatArray] = []
    mids: list[float] = []
    seen = 0
    for msg in read_messages_csv(message_csv):
        snapshot = lob.apply_message(msg)
        seen += 1
        if seen <= skip:
            continue
        depth = _depth_matrix(snapshot).reshape(-1)  # (40,)
        snaps.append(depth)
        bid_p, ask_p = depth[0], depth[2]
        mids.append(0.5 * (bid_p + ask_p) if bid_p > 0 and ask_p > 0 else (bid_p or ask_p))
        if max_snapshots is not None and len(snaps) >= max_snapshots:
            break
    matrix = np.asarray(snaps, dtype=np.float64)
    mid_arr = np.asarray(mids, dtype=np.float64)
    log.info("snapshot_matrix_built", rows=matrix.shape[0])
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, snaps=matrix, mids=mid_arr)
    return matrix, mid_arr


def make_labels(
    mids: FloatArray,
    horizon: int = LABEL_HORIZON_K,
    flat_threshold: float = LABEL_FLAT_THRESHOLD,
) -> npt.NDArray[np.int64]:
    """Label each snapshot by mid-price direction ``horizon`` steps ahead.

    Note on calibration: the PRD's nominal ``k=5`` / ``0.01%`` yields a degenerate
    all-flat labelling on this event-resolution ITCH slice — five events span
    microseconds, over which the mid almost never moves a full tick. Following the
    DeepLOB methodology (Zhang et al. 2019), which calibrates the horizon and
    threshold per stock to balance classes, the training entry point passes a
    longer horizon and a session-calibrated threshold; both remain parameters with
    the PRD values as defaults.
    """
    labels = np.full(mids.shape[0], LABEL_FLAT, dtype=np.int64)
    future = np.empty_like(mids)
    future[:-horizon] = mids[horizon:]
    future[-horizon:] = mids[-horizon:]  # tail is unlabelled and later masked out.
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(mids > 0, (future - mids) / mids, 0.0)
    labels[returns > flat_threshold] = LABEL_UP
    labels[returns < -flat_threshold] = LABEL_DOWN
    return labels


@dataclass(slots=True)
class Normalizer:
    """Per-feature z-score transform fitted on training data only."""

    mean: FloatArray
    std: FloatArray

    @classmethod
    def fit(cls, snapshots: FloatArray) -> Normalizer:
        mean = snapshots.mean(axis=0)
        std = snapshots.std(axis=0)
        std[std == 0] = 1.0  # guard constant/empty features.
        return cls(mean=mean, std=std)

    def transform(self, snapshots: FloatArray) -> FloatArray:
        return (snapshots - self.mean) / self.std

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> Normalizer:
        data = np.load(path)
        return cls(mean=data["mean"], std=data["std"])


class LOBWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding windows over a normalized snapshot matrix.

    Sample ``i`` exposes the 100 snapshots ending at index ``start+i`` and the
    label at that index. Windows are materialised lazily in ``__getitem__`` so
    only the ``(M,40)`` matrix is held in memory, not ``M`` copies of ``(100,40)``.
    """

    def __init__(
        self,
        snapshots: FloatArray,
        labels: npt.NDArray[np.int64],
        window: int = DEEPLOB_WINDOW,
        horizon: int = LABEL_HORIZON_K,
    ) -> None:
        self._snapshots = snapshots.astype(np.float32)
        self._labels = labels
        self._window = window
        self._n = snapshots.shape[0] - window - horizon + 1

    def __len__(self) -> int:
        return max(self._n, 0)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = index + self._window
        window = self._snapshots[index:end]  # (100, 40)
        x = torch.from_numpy(window).unsqueeze(0)  # (1, 100, 40) — single channel
        y = torch.tensor(self._labels[end - 1], dtype=torch.long)
        return x, y


@dataclass(slots=True)
class DatasetSplits:
    """Chronological train/val/test datasets plus the fitted normalizer."""

    train: LOBWindowDataset
    val: LOBWindowDataset
    test: LOBWindowDataset
    normalizer: Normalizer
    feature_dim: int = DEEPLOB_FEATURE_DIM


def build_splits(
    message_csv: str | Path,
    max_snapshots: int | None = None,
    skip: int = 0,
    horizon: int = LABEL_HORIZON_K,
    flat_threshold: float = LABEL_FLAT_THRESHOLD,
    cache_path: str | Path | None = None,
) -> DatasetSplits:
    """Build chronological 60/20/20 splits with leakage-free normalization."""
    snapshots, mids = build_snapshot_matrix(
        message_csv, max_snapshots, skip=skip, cache_path=cache_path
    )
    labels = make_labels(mids, horizon=horizon, flat_threshold=flat_threshold)

    n = snapshots.shape[0]
    train_end = int(n * TRAIN_FRACTION)
    val_end = int(n * (TRAIN_FRACTION + VAL_FRACTION))

    normalizer = Normalizer.fit(snapshots[:train_end])
    normed = normalizer.transform(snapshots)

    splits = DatasetSplits(
        train=LOBWindowDataset(normed[:train_end], labels[:train_end], horizon=horizon),
        val=LOBWindowDataset(normed[train_end:val_end], labels[train_end:val_end], horizon=horizon),
        test=LOBWindowDataset(normed[val_end:], labels[val_end:], horizon=horizon),
        normalizer=normalizer,
    )
    log.info(
        "dataset_splits_built",
        total=n,
        train=len(splits.train),
        val=len(splits.val),
        test=len(splits.test),
    )
    return splits
