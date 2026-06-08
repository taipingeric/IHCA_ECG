from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class SqueezeExcitation1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.pool(x).squeeze(-1)
        weights = self.fc(weights).unsqueeze(-1)
        return x * weights


class ResidualSEBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 12,
        stride: int = 1,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.main = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            SqueezeExcitation1D(out_channels, reduction=se_reduction),
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.main(x)
        shortcut = self.shortcut(x)
        if y.shape[-1] != shortcut.shape[-1]:
            length = min(y.shape[-1], shortcut.shape[-1])
            y = y[..., :length]
            shortcut = shortcut[..., :length]
        return F.relu(y + shortcut, inplace=True)


@dataclass(frozen=True)
class ECGResNetSENetConfig:
    in_channels: int = 12
    num_blocks: int = 8
    base_filters: int = 64
    kernel_size: int = 12
    se_reduction: int = 16
    dropout: float = 0.5
    downsample_every: int = 2


class ECGResNetSENet(nn.Module):
    """1D ECG CNN matching the manuscript's ResNet + SENet training method.

    Default channels are 64*k, where k starts at 1 and increments every two
    residual blocks: 64, 64, 128, 128, 192, 192, 256, 256.
    Downsampling is also applied every two blocks, yielding a total factor 2^4.
    The model returns logits; apply sigmoid for probabilities.
    """

    def __init__(self, config: ECGResNetSENetConfig | None = None, **kwargs: object) -> None:
        super().__init__()
        if config is None:
            config = ECGResNetSENetConfig(**kwargs)
        self.config = config

        blocks: list[nn.Module] = []
        in_channels = config.in_channels
        for block_idx in range(config.num_blocks):
            k = block_idx // 2 + 1
            out_channels = config.base_filters * k
            stride = 2 if block_idx % config.downsample_every == 0 else 1
            blocks.append(
                ResidualSEBlock1D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=config.kernel_size,
                    stride=stride,
                    se_reduction=config.se_reduction,
                )
            )
            in_channels = out_channels

        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (batch, channels, length), got {tuple(x.shape)}")
        x = self.blocks(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)
