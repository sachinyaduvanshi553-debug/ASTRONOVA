"""
Optimized Patch-based Solar Transformer.
Enhances the baseline Transformer with:
1. Pre-LN architecture with residual connections and stable gradient flow.
2. Multiple temporal pooling mechanisms:
   - 'flatten': Flatten all patch embeddings -> Linear
   - 'mean': Mean temporal pooling across patches
   - 'attention': Learnable multi-head attention pooling
   - 'cls_token': Prepend learnable [CLS] token
3. Learnable or sinusoidal positional encodings.
4. Flexible patch size (1, 2, 3, 4 hours), embedding dimension, layers, and heads.
"""

import math
from typing import Literal, Optional
import torch
import torch.nn as nn
from models.baseline_transformer import PositionalEncoding


class AttentionPooling(nn.Module):
    """
    Learnable attention-based temporal aggregation.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, N, D)
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)  # (B, 1, D)
        out, _ = self.attn(q, x, x)       # (B, 1, D)
        return out.squeeze(1)             # (B, D)


class AstroNovaOptimizedTransformer(nn.Module):
    """
    Research-grade Optimized Patch Transformer for Solar Flare Forecasting.
    """

    def __init__(
        self,
        seq_len: int = 24,
        num_features: int = 16,
        patch_size: int = 2,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        pooling: Literal["flatten", "mean", "attention", "cls_token"] = "attention",
        pos_encoding_type: Literal["sinusoidal", "learnable"] = "learnable",
        activation: str = "gelu",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.d_model = d_model
        self.pooling = pooling
        self.pos_encoding_type = pos_encoding_type

        # 1. Patch extraction & projection
        patch_dim = patch_size * num_features
        self.patch_projection = nn.Sequential(
            nn.Linear(patch_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # 2. [CLS] token if selected
        if self.pooling == "cls_token":
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            eff_patches = self.num_patches + 1
        else:
            self.cls_token = None
            eff_patches = self.num_patches

        # 3. Positional encoding
        if pos_encoding_type == "learnable":
            self.pos_embedding = nn.Parameter(torch.randn(1, eff_patches, d_model) * 0.02)
            self.sin_pos_encoder = None
        else:
            self.pos_embedding = None
            self.sin_pos_encoder = PositionalEncoding(d_model=d_model, max_len=eff_patches + 10)

        self.emb_dropout = nn.Dropout(p=dropout)

        # 4. Pre-LN Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for better gradient flow
            activation=activation,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # 5. Pooling layer
        if self.pooling == "flatten":
            self.flatten_linear = nn.Linear(self.num_patches * d_model, d_model)
        elif self.pooling == "attention":
            self.attn_pooling = AttentionPooling(d_model)

        # 6. Classification Head with LayerNorm and GELU
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input x: (B, 24, 16)
        Output: (B, 1) flare probability
        """
        B, T, F = x.shape

        # Patch extraction: (B, N, P * F)
        patches = x.view(B, self.num_patches, self.patch_size * F)
        h = self.patch_projection(patches)  # (B, N, D)

        # Add CLS token if configured
        if self.pooling == "cls_token" and self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1)
            h = torch.cat([cls, h], dim=1)  # (B, N+1, D)

        # Positional Encoding
        if self.pos_embedding is not None:
            h = h + self.pos_embedding
        elif self.sin_pos_encoder is not None:
            h = self.sin_pos_encoder(h)

        h = self.emb_dropout(h)

        # Transformer Encoding
        encoded = self.transformer_encoder(h)  # (B, N_eff, D)

        # Pooling
        if self.pooling == "cls_token":
            pooled = encoded[:, 0, :]  # Extract [CLS] token representation
        elif self.pooling == "mean":
            pooled = encoded.mean(dim=1)
        elif self.pooling == "attention":
            pooled = self.attn_pooling(encoded)
        elif self.pooling == "flatten":
            flat = encoded.reshape(B, -1)
            pooled = self.flatten_linear(flat)
        else:
            pooled = encoded.mean(dim=1)

        # Classification Head
        logits = self.head(pooled)  # (B, 1)
        prob = torch.sigmoid(logits)
        return prob
