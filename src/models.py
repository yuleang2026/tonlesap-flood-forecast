"""Lightweight Static U-Net and Spatio-Temporal ConvLSTM U-Net architectures."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv2d + BatchNorm2d + ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvLSTMCell(nn.Module):
    """2D Convolutional LSTM cell for spatio-temporal feature recurrence."""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            input_dim + hidden_dim,
            4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        gates = self.conv(torch.cat([x, h_prev], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        c_next = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next

    def init_state(self, batch_size: int, spatial_size: Tuple[int, int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = spatial_size
        zeros = torch.zeros(batch_size, self.hidden_dim, h, w, device=device)
        return zeros, zeros.clone()


class _UNetEncoder(nn.Module):
    """Shared 3-level U-Net encoder returning multi-scale skip features."""

    def __init__(self, in_channels: int, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        b = self.enc3(self.pool(s2))
        return s1, s2, b


class _UNetDecoder(nn.Module):
    """3-level U-Net decoder from bottleneck + skip features to logits."""

    def __init__(self, base_channels: int = 32, out_channels: int = 1) -> None:
        super().__init__()
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, s1: torch.Tensor, s2: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = self.up2(b)
        if x.shape[-2:] != s2.shape[-2:]:
            x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, s2], dim=1))

        x = self.up1(x)
        if x.shape[-2:] != s1.shape[-2:]:
            x = F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, s1], dim=1))
        return self.head(x)


class StaticUNet(nn.Module):
    """Baseline 2: Predicts t+1 flood mask logits from single frame t (B, C, H, W)."""

    def __init__(self, in_channels: int, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder = _UNetEncoder(in_channels, base_channels)
        self.decoder = _UNetDecoder(base_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, s2, b = self.encoder(x)
        return self.decoder(s1, s2, b)


class SpatioTemporalUNet(nn.Module):
    """Proposed Model: Shared U-Net encoder + ConvLSTM bottleneck over sequence (B, T, C, H, W)."""

    def __init__(self, in_channels: int, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder = _UNetEncoder(in_channels, base_channels)
        bottleneck_ch = base_channels * 4
        self.convlstm = ConvLSTMCell(input_dim=bottleneck_ch, hidden_dim=bottleneck_ch, kernel_size=3)
        self.decoder = _UNetDecoder(base_channels, out_channels)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _, _, _ = x_seq.shape
        state = None
        last_s1 = last_s2 = None

        for t in range(seq_len):
            s1, s2, b = self.encoder(x_seq[:, t])
            if state is None:
                state = self.convlstm.init_state(batch_size, b.shape[-2:], b.device)
            h, c = self.convlstm(b, state)
            state = (h, c)
            last_s1, last_s2 = s1, s2

        return self.decoder(last_s1, last_s2, state[0])


def count_parameters(model: nn.Module) -> int:
    """Return number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
