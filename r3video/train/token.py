"""STA-V baseline: a single learned text-embedding token prepended to a frozen model's prompt embeddings
(video analogue of Single Token Alignment, ACL 2026 Findings)."""
from __future__ import annotations

import torch
import torch.nn as nn


def prepend_token(embeds: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """embeds (B, S, D) zero-padded; token (D,). Keeps length S by dropping the last (pad) position."""
    tok = token.view(1, 1, -1).expand(embeds.shape[0], 1, -1).to(embeds.dtype)
    return torch.cat([tok, embeds[:, :-1]], dim=1)


class SafetyToken(nn.Module):
    def __init__(self, dim: int, init: torch.Tensor | None = None):
        super().__init__()
        v = init.clone().float() if init is not None else torch.zeros(dim)
        self.v = nn.Parameter(v)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        return prepend_token(embeds, self.v)
