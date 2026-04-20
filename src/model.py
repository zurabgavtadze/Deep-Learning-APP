"""Model definition."""

from typing import Sequence

import torch
from torch import Tensor, nn


class MultiTaskMLPRegressor(nn.Module):
    """Simple shared MLP with two regression heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128,),
        dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {input_dim}")
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer size")
        if not 0.0 <= dropout_prob < 1.0:
            raise ValueError(f"dropout_prob must be in [0, 1), got {dropout_prob}")

        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout_prob > 0:
                layers.append(nn.Dropout(dropout_prob))
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.price_head = nn.Linear(current_dim, 1)
        self.lot_area_head = nn.Linear(current_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Return predicted log price and log lot area."""
        features = self.backbone(x)
        price_prediction = self.price_head(features)
        lot_area_prediction = self.lot_area_head(features)
        return torch.cat([price_prediction, lot_area_prediction], dim=1)
