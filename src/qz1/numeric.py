# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch encoder for pure exact integer/rational records."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from .exact_number import ExactNumber, ExactNumberRecord, encode_exact_number


class ExactNumberEncoder(nn.Module):
    """Encode exact rational digit pairs into a model_dim feature vector.

    This encoder is a learned representation, not an arithmetic engine.
    Exact source values remain in the Fraction-backed scratchpad. Positional
    digit interactions preserve digit order without self-attention.
    """

    def __init__(self, model_dim: int, *, max_digits: int = 128) -> None:
        super().__init__()
        for value, name in ((model_dim, "model_dim"), (max_digits, "max_digits")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.model_dim = model_dim
        self.max_digits = max_digits
        self.digit_embedding = nn.Embedding(10, model_dim)
        self.position_embedding = nn.Embedding(max_digits, model_dim)
        self.role_embedding = nn.Embedding(2, model_dim)
        self.sign_embedding = nn.Embedding(3, model_dim)
        self.length_embedding = nn.Embedding(max_digits + 1, model_dim)
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, values: Sequence[ExactNumber]) -> Tensor:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("values must be a sequence of exact int/Fraction values")
        if len(values) == 0:
            raise ValueError("at least one exact number is required")

        records = [
            encode_exact_number(value, max_digits=self.max_digits)
            for value in values
        ]
        batch = len(records)
        device = self.digit_embedding.weight.device
        numerator = torch.zeros(batch, self.max_digits, device=device, dtype=torch.long)
        denominator = torch.zeros_like(numerator)
        numerator_lengths = torch.empty(batch, device=device, dtype=torch.long)
        denominator_lengths = torch.empty_like(numerator_lengths)
        signs = torch.empty(batch, device=device, dtype=torch.long)

        for row, record in enumerate(records):
            n_digits = record.numerator_digits
            d_digits = record.denominator_digits
            numerator[row, :len(n_digits)] = torch.tensor(n_digits, device=device)
            denominator[row, :len(d_digits)] = torch.tensor(d_digits, device=device)
            numerator_lengths[row] = len(n_digits)
            denominator_lengths[row] = len(d_digits)
            signs[row] = record.sign + 1

        positions = torch.arange(self.max_digits, device=device).unsqueeze(0)
        num_mask = positions < numerator_lengths.unsqueeze(1)
        den_mask = positions < denominator_lengths.unsqueeze(1)
        position_features = self.position_embedding(positions)

        num_features = (
            self.digit_embedding(numerator) * position_features
            + self.role_embedding.weight[0]
        )
        den_features = (
            self.digit_embedding(denominator) * position_features
            + self.role_embedding.weight[1]
        )
        num_pool = (
            num_features * num_mask.unsqueeze(-1)
        ).sum(dim=1) / numerator_lengths.unsqueeze(-1)
        den_pool = (
            den_features * den_mask.unsqueeze(-1)
        ).sum(dim=1) / denominator_lengths.unsqueeze(-1)

        features = (
            num_pool
            + den_pool
            + self.sign_embedding(signs)
            + self.length_embedding(numerator_lengths)
            + self.length_embedding(denominator_lengths)
        )
        return self.norm(features)


__all__ = ["ExactNumberEncoder", "ExactNumber", "ExactNumberRecord", "encode_exact_number"]
