"""
Bidirectional LSTM Baseline Model for Solar Flare Forecasting.
Processes the identical (B, 24, 16) temporal sequence.
"""

import torch
import torch.nn as nn


class SolarBiLSTM(nn.Module):
    """
    Bidirectional LSTM with recurrent dropout and attention aggregation.
    """

    def __init__(
        self,
        input_size: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, 24, 16)
        lstm_out, (hn, _) = self.lstm(x)  # lstm_out: (B, 24, 2*hidden_size)
        # Global temporal average pooling
        pooled = lstm_out.mean(dim=1)
        logits = self.fc(pooled)
        return torch.sigmoid(logits)
