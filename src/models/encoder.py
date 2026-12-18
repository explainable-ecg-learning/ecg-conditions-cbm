"""1D Multi-Scale xResNet-D + Squeeze-Excitation encoder operating on calibrated physical mV ECGs."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    """Squeeze-and-excitation channel attention for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1)
        scale = F.silu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale)).unsqueeze(-1)
        return x * scale


class ResBlock1D(nn.Module):
    """1D xResNet-D Residual block with avg-pool downsampling shortcut, BatchNorm, GELU, Dropout, and SE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.se = SEBlock1D(out_ch)

        # xResNet-D shortcut: AvgPool1d before 1x1 projection preserves all temporal samples on downsampling.
        shortcut_layers = []
        if stride != 1:
            shortcut_layers.append(nn.AvgPool1d(kernel_size=stride, stride=stride, ceil_mode=True))
        if in_ch != out_ch:
            shortcut_layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=1, bias=False))
            shortcut_layers.append(nn.BatchNorm1d(out_ch))
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.gelu(out + self.shortcut(x))


class MultiScaleStem1D(nn.Module):
    """Multi-scale parallel 1D stem with kernels k in {5, 11, 21} and stride-2 downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: Sequence[int] = (5, 11, 21),
    ) -> None:
        super().__init__()
        branch_ch = max(out_channels // 2, 8)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        in_channels,
                        branch_ch,
                        kernel_size=k,
                        stride=2,
                        padding=k // 2,
                        bias=False,
                    ),
                    nn.BatchNorm1d(branch_ch),
                    nn.GELU(),
                )
                for k in kernel_sizes
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(branch_ch * len(kernel_sizes), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(feats, dim=1))


class AttentionPool1D(nn.Module):
    """Temporal attention pooling `(B, C, T) -> (B, C)`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 4, 32)
        self.attn = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(x), dim=-1)  # (B, 1, T)
        return torch.sum(x * weights, dim=-1)


class SEResNet1D(nn.Module):
    """Calibrated-mV 12-lead ECG encoder ``(B, 12, 1000|5000) -> z in R^{512}`` (for base_channels=64).

    Operates directly on calibrated physical mV signals with zero per-record z-normalization.
    """

    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 64,
        dropout: float = 0.2,
        mc_dropout_rate: float = 0.1,
        input_sr: int = 100,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.latent_dim = int(base_channels * 8)
        self.mc_dropout_rate = float(mc_dropout_rate)
        self.input_sr = int(input_sr)

        c1 = self.base_channels
        c2 = self.base_channels * 2
        c3 = self.base_channels * 4
        c4 = self.base_channels * 8

        if self.input_sr == 500:
            # 8x high-resolution temporal stem (T=5000 -> 625) matching physical receptive field
            self.stem: nn.Module = nn.Sequential(
                MultiScaleStem1D(self.in_channels, c1, kernel_sizes=(15, 31, 61)),
                nn.Conv1d(c1, c1, kernel_size=15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
                nn.Conv1d(c1, c1, kernel_size=9, stride=2, padding=4, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
            )
        elif self.input_sr == 100:
            self.stem = MultiScaleStem1D(self.in_channels, c1, kernel_sizes=(5, 11, 21))
        else:
            raise ValueError(f"Unsupported input_sr={self.input_sr}; expected 100 or 500.")
        self.stage1 = nn.Sequential(
            ResBlock1D(c1, c1, stride=1, dropout=dropout * 0.5),
            ResBlock1D(c1, c1, stride=1, dropout=dropout * 0.5),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(c1, c2, stride=2, dropout=dropout * 0.5),
            ResBlock1D(c2, c2, stride=1, dropout=dropout * 0.5),
        )
        self.stage3 = nn.Sequential(
            ResBlock1D(c2, c3, stride=2, dropout=dropout * 0.75),
            ResBlock1D(c3, c3, stride=1, dropout=dropout * 0.75),
        )
        self.stage4 = nn.Sequential(
            ResBlock1D(c3, c4, stride=2, dropout=dropout),
            ResBlock1D(c4, c4, stride=1, dropout=dropout),
        )

        self.attn_pool = AttentionPool1D(c4)
        self.proj = nn.Linear(c4 * 3, c4)
        self.norm = nn.LayerNorm(c4)

    def forward(self, x: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)

        pooled = torch.cat(
            [self.attn_pool(h), h.amax(dim=-1), h.mean(dim=-1)],
            dim=-1,
        )
        z = self.norm(self.proj(pooled))
        if self.mc_dropout_rate > 0:
            # BatchNorm layers remain in eval() during inference while MC-Dropout stays active when mc_dropout=True.
            z = F.dropout(z, p=self.mc_dropout_rate, training=self.training or mc_dropout)
        return z
