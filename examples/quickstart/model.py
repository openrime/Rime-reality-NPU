"""Minimal deterministic PyTorch model for the OpenNPU v1.0 quickstart."""
from __future__ import annotations

import torch
import torch.nn as nn


class QuickstartMLP(nn.Module):
    """Two-layer MLP with ReLU activation (64 -> 64 -> 64)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 64, bias=False)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def build_model() -> nn.Module:
    torch.manual_seed(0)
    model = QuickstartMLP().eval()
    with torch.no_grad():
        nn.init.normal_(model.fc1.weight, mean=0.0, std=0.08)
        nn.init.normal_(model.fc2.weight, mean=0.0, std=0.08)
    return model
