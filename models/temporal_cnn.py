"""
Temporal CNN + Transformer Hybrid Forecaster.
Combines 1D temporal convolutions for local feature extraction with self-attention for long-range dynamics.
"""

import torch
import torch.nn as nn


class TemporalCNNTransformer(nn.Module):
    """
    Hybrid Conv1D feature extractor + Transformer Encoder.
    """

    def __init__(
        self,
        input_size: int = 16,
        conv_channels: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        # Conv1D expects (B, C, L)
        self.conv1 = nn.Conv1d(input_size, conv_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(conv_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(conv_channels, d_model, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 24, 16)
        B, T, F = x.shape
        x_trans = x.transpose(1, 2)  # (B, 16, 24)
        c1 = self.relu(self.bn1(self.conv1(x_trans)))
        c2 = self.relu(self.bn2(self.conv2(c1)))  # (B, d_model, 24)
        c_seq = c2.transpose(1, 2)  # (B, 24, d_model)

        encoded = self.transformer(c_seq)  # (B, 24, d_model)
        pooled = encoded.mean(dim=1)  # (B, d_model)
        logits = self.classifier(pooled)
        return torch.sigmoid(logits)
