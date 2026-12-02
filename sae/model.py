"""Standard ReLU sparse autoencoder with an L1 sparsity penalty.

    f     = relu((x - b_dec) @ W_enc + b_enc)
    x_hat = f @ W_dec + b_dec            (W_dec rows kept at unit norm)
    loss  = sum_i (x - x_hat)^2 + l1 * sum_j f_j

Inputs are expected to be scaled so the typical activation norm is sqrt(d_in)
(`norm_scale`, set once from data), which keeps one l1 coefficient meaningful
across layers and models. L0 is emergent, which is what the fidelity
comparison needs (a TopK SAE would pin L0 by construction).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class SAEConfig:
    d_in: int
    d_sae: int
    seed: int = 0


class SAE(nn.Module):
    norm_scale: torch.Tensor

    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        w = torch.randn(cfg.d_sae, cfg.d_in, generator=g)
        w = w / w.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(w)
        self.W_enc = nn.Parameter(w.t().contiguous())
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in))
        self.register_buffer("norm_scale", torch.ones(()))  # x_normed = x * norm_scale

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    @torch.no_grad()
    def reconstruct_raw(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Raw activations in, raw reconstruction out (applies and removes norm_scale)."""
        x_hat, _ = self(x_raw.float() * self.norm_scale)
        return x_hat / self.norm_scale

    def save(self, path, **extra) -> None:
        torch.save({"cfg": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple[SAE, dict]:
        blob = torch.load(path, map_location=device, weights_only=False)
        sae = cls(SAEConfig(**blob["cfg"]))
        sae.load_state_dict(blob["state"])
        return sae.to(device), {k: v for k, v in blob.items() if k not in ("cfg", "state")}
