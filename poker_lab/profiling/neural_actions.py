"""CPU and CUDA models for next-action prediction on public action prefixes."""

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
            sample = torch.arange(len(context), device=context.device)
            history = outputs[sample, (length - 1).clamp(min=0)]
            history = history * (length > 0)[:, None]
        return self.head(torch.cat((context, history), dim=1))


class ResidualActionNet(nn.Module):
    """Four residual MLP blocks over the same features as the compact MLP."""

    def __init__(self, n_context: int, prefix_shape: tuple[int, int]):
        super().__init__()
        width = 192
        self.project = nn.Linear(n_context + prefix_shape[0] * prefix_shape[1], width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(2 * width, width),
            )
            for _ in range(4)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, context: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        x = self.project(torch.cat((context, prefix.flatten(1)), dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)


class AttentionActionNet(nn.Module):
    """Attends over earlier actions and a token representing the decision about to be made."""

    def __init__(self, n_context: int, prefix_shape: tuple[int, int]):
        super().__init__()
        length, token_width = prefix_shape
        width = 96
        self.context = nn.Linear(n_context, width)
        self.action = nn.Linear(token_width, width)
        self.positions = nn.Parameter(torch.empty(length + 1, width))
        nn.init.normal_(self.positions, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=192,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=3, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        # TransformerEncoder clones the template. Reinitialize matrix weights independently.
        for parameter in self.encoder.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        self.output = nn.Linear(width, 3)

    def forward(self, context: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat((self.context(context)[:, None, :], self.action(prefix)), dim=1)
        padding = prefix[:, :, 0] == 0
        mask = F.pad(padding, (1, 0), value=False)  # the context token is always visible
        out = self.encoder(tokens + self.positions, src_key_padding_mask=mask)
        return self.output(out[:, 0])


class NeuralActionPredictor:
    """Fit on the chosen device and return NumPy logits for calibration."""

    def __init__(
        self,
        *,
        recurrent: bool,
        seed: int,
        epochs: int,
        device: str = "cpu",
        architecture: str = "compact",
        batch_size: int = 512,
    ):
        if architecture not in ("compact", "residual", "attention"):
            raise ValueError(f"unknown action network {architecture!r}")
        if recurrent and architecture != "compact":
            raise ValueError("the recurrent option belongs to the compact action network")
        self.recurrent = recurrent
        self.seed = seed
        self.epochs = epochs
        self.device = torch.device(device)
        self.architecture = architecture
        self.batch_size = batch_size

    def fit(self, context: np.ndarray, prefix: np.ndarray, y: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.mean = context.mean(axis=0)
        sd = context.std(axis=0)
        self.scale = np.where(sd < 1e-5, 1.0, sd)
        shapes = (context.shape[1], prefix.shape[1:])
        if self.architecture == "compact":
            net = ActionNet(*shapes, recurrent=self.recurrent)
        elif self.architecture == "residual":
            net = ResidualActionNet(*shapes)
        else:
            net = AttentionActionNet(*shapes)
        self.net = net.to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.002)
        x, seq = self._tensors(context, prefix)
        labels = torch.as_tensor(y, dtype=torch.long, device=self.device)
        self.net.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(y), generator=generator).to(self.device)
            for batch in order.split(self.batch_size):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.net(x[batch], seq[batch]), labels[batch])
                loss.backward()
                opt.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _tensors(
        self, context: np.ndarray, prefix: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(
                np.clip((context - self.mean) / self.scale, -10, 10),
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(prefix, dtype=torch.float32, device=self.device),
        )

    def logits(self, context: np.ndarray, prefix: np.ndarray) -> np.ndarray:
        self.net.eval()
        x, seq = self._tensors(context, prefix)
        with torch.inference_mode():
            return (
                torch.cat(
                    [self.net(a, b) for a, b in zip(x.split(2048), seq.split(2048), strict=True)]
                )
                .cpu()
                .numpy()
            )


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
