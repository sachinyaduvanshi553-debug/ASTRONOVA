"""
Base Paper Baseline Patch-based Transformer Model.
Exact implementation of the deep learning architecture from:
'Prediction of Solar Flares Using Photospheric Magnetic Field Parameters with Deep Learning'
(Chaudhary et al., 2026).

Architecture:
Input: (B, 24, 16)
↓
2-hour non-overlapping patch extraction (P=2, N=12)
↓
Linear projection to D=128
↓
Positional encoding
↓
Transformer Encoder (Multi-head Self-Attention + FFN)
↓
Output aggregation (Flatten to (B, N*D) -> Linear -> (B, D))
↓
Classification head (Linear -> (B, 1) -> Sigmoid)
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding for patch sequences.
    """

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, N, D)
        return x + self.pe[:, : x.size(1), :]


class AstroNovaBaselineTransformer(nn.Module):
    """
    Reproduces the base-paper baseline Transformer.
    """

    def __init__(
        self,
        seq_len: int = 24,
        num_features: int = 16,
        patch_size: int = 2,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size  # 24 // 2 = 12 patches
        self.d_model = d_model

        # 1. Patch Extraction + Linear Projection
        patch_dim = patch_size * num_features  # 2 * 16 = 32
        self.patch_projection = nn.Linear(patch_dim, d_model)

        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=self.num_patches + 10)

        # 3. Transformer Encoder Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 4. Output Aggregation: Flatten (N * D) -> Linear -> D
        self.flatten_linear = nn.Linear(self.num_patches * d_model, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

        # 5. Classification Output Head: D -> 1 -> Sigmoid
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input x: (B, 24, 16)
        Output: (B, 1) predicted probability in [0, 1]
        """
        B, T, F = x.shape

        # Patch extraction: reshape (B, T, F) -> (B, N, P * F)
        # N = 12, P = 2, F = 16
        patches = x.view(B, self.num_patches, self.patch_size * F)

        # Linear projection to d_model: (B, N, D)
        h = self.patch_projection(patches)

        # Add positional encoding
        h = self.pos_encoder(h)

        # Transformer encoder
        encoded = self.transformer_encoder(h)  # (B, N, D)

        # Flatten patch representations: (B, N * D)
        flat = encoded.reshape(B, -1)

        # Aggregate features
        agg = self.dropout(self.relu(self.flatten_linear(flat)))  # (B, D)

        # Final classification probability
        logits = self.classifier(agg)  # (B, 1)
        prob = torch.sigmoid(logits)
        return prob
