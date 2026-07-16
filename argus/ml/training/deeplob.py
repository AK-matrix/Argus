"""DeepLOB — deep CNN + inception + LSTM for LOB direction (Zhang et al. 2019).

Input ``(B, 1, T=100, F=40)``. Three convolutional blocks progressively collapse
the 40-feature axis (price/size pairs -> levels -> a single channel) while
convolving over time; an inception module mixes three temporal receptive fields;
an LSTM summarises the temporal axis; a linear head emits three logits. Softmax is
applied inside ``forward`` so the exported ONNX graph outputs probabilities that
sum to 1 — the serving contract.
"""

from __future__ import annotations

import torch
from torch import nn

from argus.constants import NUM_CLASSES


class _Inception(nn.Module):
    """Three parallel temporal receptive fields concatenated on the channel axis."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.path1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, (1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(out_ch, out_ch, (3, 1), padding=(1, 0)),
            nn.LeakyReLU(0.01),
        )
        self.path2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, (1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(out_ch, out_ch, (5, 1), padding=(2, 0)),
            nn.LeakyReLU(0.01),
        )
        self.path3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_ch, out_ch, (1, 1)),
            nn.LeakyReLU(0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.path1(x), self.path2(x), self.path3(x)], dim=1)


class DeepLOB(nn.Module):
    """DeepLOB classifier over a 100x40 order-book window."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # Block 1: pair price/size (stride 2 over features) then convolve in time.
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, (1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
        )
        # Block 2: collapse level pairs (20 -> 10).
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
        )
        # Block 3: collapse the remaining 10 features to a single channel.
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 10)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
        )
        self.inception = _Inception(32, 64)
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)  # (B, 32, T', 1)
        x = self.inception(x)  # (B, 192, T', 1)
        x = x.squeeze(-1).permute(0, 2, 1)  # (B, T', 192)
        x, _ = self.lstm(x)
        logits = self.fc(x[:, -1, :])  # last time step
        return torch.softmax(logits, dim=1)
