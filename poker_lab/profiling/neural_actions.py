"""Small CPU models for next-action prediction on public features and action prefixes."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F

from poker_lab.evaluation.metrics import log_loss


class ActionNet(nn.Module):
    def __init__(self, n_context: int, prefix_shape: tuple[int, int], *, recurrent: bool):
        super().__init__()
        length, width = prefix_shape
        self.gru = nn.GRU(width, 24, batch_first=True) if recurrent else None
        n_prefix = 24 if recurrent else length * width
        self.head = nn.Sequential(
            nn.Linear(n_context + n_prefix, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, context: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        if self.gru is None:
            history = prefix.flatten(1)
        else:
            # Padding follows the real tokens. Its first feature is a zero validity flag.
            length = prefix[:, :, 0].sum(dim=1).long()
            outputs, _ = self.gru(prefix)
            history = outputs[torch.arange(len(context)), (length - 1).clamp(min=0)]
            history = history * (length > 0)[:, None]
        return self.head(torch.cat((context, history), dim=1))


class NeuralActionPredictor:
    """Fit a fixed-size MLP or GRU on public data and return CPU logits."""

    def __init__(self, *, recurrent: bool, seed: int, epochs: int):
        self.recurrent = recurrent
        self.seed = seed
        self.epochs = epochs

    def fit(self, context: np.ndarray, prefix: np.ndarray, y: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.mean = context.mean(axis=0)
        sd = context.std(axis=0)
        self.scale = np.where(sd < 1e-5, 1.0, sd)
        self.net = ActionNet(context.shape[1], prefix.shape[1:], recurrent=self.recurrent)
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.002)
        x, seq = self._tensors(context, prefix)
        labels = torch.as_tensor(y, dtype=torch.long)
        self.net.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(y), generator=generator).split(512):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.net(x[batch], seq[batch]), labels[batch])
                loss.backward()
                opt.step()

    def _tensors(
        self, context: np.ndarray, prefix: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(
                np.clip((context - self.mean) / self.scale, -10, 10), dtype=torch.float32
            ),
            torch.as_tensor(prefix, dtype=torch.float32),
        )

    def logits(self, context: np.ndarray, prefix: np.ndarray) -> np.ndarray:
        self.net.eval()
        x, seq = self._tensors(context, prefix)
        with torch.inference_mode():
            return torch.cat(
                [self.net(a, b) for a, b in zip(x.split(2048), seq.split(2048), strict=True)]
            ).numpy()


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit one temperature on the separate calibration population."""
    result = minimize_scalar(
        lambda log_t: log_loss(y, softmax(logits / np.exp(log_t), axis=1)),
        bounds=(-2.0, 2.0),
        method="bounded",
    )
    if not result.success:
        raise RuntimeError("temperature calibration failed")
    return float(np.exp(result.x))
