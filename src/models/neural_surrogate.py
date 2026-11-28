"""Independent PyTorch multi-output neural surrogate architectures for 2D airfoils.

Predicts [Cl, log10(Cd), Cm] in standardized target space using:
1. ResNetMLP: Tabular residual MLP operating on CST + PCA + descriptors + flow features.
2. AirfoilConvSurrogate: Dual-branch 1D-CNN encoding raw (yss, yps) surface profiles
   fused with physical descriptors and flow conditions.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Pre-LayerNorm residual MLP block with SiLU activation and light dropout."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetMLP(nn.Module):
    """Residual Multi-Layer Perceptron for tabular airfoil + flow features."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class AirfoilConvSurrogate(nn.Module):
    """Dual-branch 1D-CNN + descriptor/flow fusion surrogate."""

    def __init__(
        self,
        tabular_dim: int,
        out_dim: int = 3,
        conv_channels: Sequence[int] = (32, 64, 96),
        hidden_dim: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        c1, c2, c3 = conv_channels
        self.shape_encoder = nn.Sequential(
            nn.Conv1d(2, c1, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=5, stride=5),
            nn.Flatten(),
        )
        shape_feat_dim = c3 * 5
        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(shape_feat_dim + hidden_dim // 2, hidden_dim),
            ResidualBlock(hidden_dim, dropout=dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, shape_seq: torch.Tensor, tab_x: torch.Tensor) -> torch.Tensor:
        s = self.shape_encoder(shape_seq)
        t = self.tab_proj(tab_x)
        return self.fusion(torch.cat([s, t], dim=-1))
